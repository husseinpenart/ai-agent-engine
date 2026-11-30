using System.Diagnostics;
using Microsoft.Extensions.Options;

namespace ai_agent.Services;

public enum ServerKind { Coder, Vision }

/// <summary>
/// Starts, health-checks and stops the llama-server processes (coder + vision) so nobody has to run .bat files.
/// - starts on demand (or at app start), hidden, with output written to logs\llama-*.log
/// - if a server is already answering on the port (e.g. started by hand), it is reused and left alone
/// - only one model is kept loaded at a time (ExclusiveServers) to fit small VRAM
/// - everything is stopped after IdleMinutes without requests and when the backend exits
/// </summary>
public sealed class LlamaServerManager(
    IOptions<ModelOptions> options,
    IHttpClientFactory httpFactory,
    ILogger<LlamaServerManager> logger) : IDisposable
{
    private readonly ModelOptions _s = options.Value;
    private readonly SemaphoreSlim _lock = new(1, 1);
    private readonly Dictionary<ServerKind, Instance> _running = new();
    private Timer? _idleTimer;
    private volatile bool _disposed;

    public async Task EnsureAsync(ServerKind kind, CancellationToken cancellationToken)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _idleTimer?.Dispose();
            _idleTimer = null;

            var url = UrlOf(kind);

            if (_s.ManageServers && _s.ExclusiveServers)
            {
                foreach (var other in _running.Keys.Where(k => k != kind).ToList())
                    StopCore(other);
            }

            if (_running.TryGetValue(kind, out var existing))
            {
                if (!existing.Process.HasExited && await IsHealthyAsync(url, cancellationToken))
                    return;
                StopCore(kind);
            }

            // Already running (for example started by hand with start-coder.bat): just use it.
            if (await IsHealthyAsync(url, cancellationToken))
                return;

            if (!_s.ManageServers)
                throw new InvalidOperationException($"llama-server is not running at {url} and Model:ManageServers is off. Start it with the start-*.bat file.");

            var instance = Start(kind, url);
            _running[kind] = instance;
            try
            {
                await WaitReadyAsync(kind, instance, url, cancellationToken);
            }
            catch
            {
                StopCore(kind);
                throw;
            }
        }
        finally
        {
            _lock.Release();
        }
    }

    /// <summary>Call after each request: unloads the models after IdleMinutes without activity.</summary>
    public void ScheduleIdleStop()
    {
        if (_disposed || !_s.ManageServers) return;

        _idleTimer?.Dispose();
        _idleTimer = new Timer(_ =>
        {
            try
            {
                if (_disposed || !_lock.Wait(0)) return;
                try
                {
                    if (_running.Count == 0) return;
                    foreach (var kind in _running.Keys.ToList()) StopCore(kind);
                    logger.LogInformation("Stopped llama-server after {Minutes} idle minutes", _s.IdleMinutes);
                }
                finally
                {
                    _lock.Release();
                }
            }
            catch (ObjectDisposedException)
            {
            }
        }, null, TimeSpan.FromMinutes(Math.Max(1, _s.IdleMinutes)), Timeout.InfiniteTimeSpan);
    }

    // ---------------------------------------------------------------------

    private Instance Start(ServerKind kind, string url)
    {
        var exe = Environment.ExpandEnvironmentVariables(_s.ServerExePath);
        if (!File.Exists(exe))
            throw new FileNotFoundException($"llama-server executable not found: {exe}. Set Model:ServerExePath in appsettings.json.", exe);

        var port = new Uri(url).Port;
        var psi = new ProcessStartInfo(exe)
        {
            WorkingDirectory = Path.GetDirectoryName(exe)!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (var arg in BuildArgs(kind, port)) psi.ArgumentList.Add(arg);

        var logDir = Path.Combine(AppContext.BaseDirectory, "logs");
        Directory.CreateDirectory(logDir);
        var logPath = Path.Combine(logDir, $"llama-{kind.ToString().ToLowerInvariant()}.log");
        var writer = new StreamWriter(new FileStream(logPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };

        var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        var instance = new Instance(process, writer);

        process.OutputDataReceived += (_, e) => instance.Pump(e.Data);
        process.ErrorDataReceived += (_, e) => instance.Pump(e.Data);

        logger.LogInformation("Starting llama-server ({Kind}): {Exe} {Args}", kind, exe, string.Join(' ', psi.ArgumentList));
        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();

        try
        {
            instance.Job = ChildProcessJob.Attach(process);
        }
        catch (Exception ex)
        {
            logger.LogWarning(ex, "Could not attach llama-server to a job object; it will not auto-close if the backend is killed");
        }

        logger.LogInformation("llama-server ({Kind}) log: {Log}", kind, logPath);
        return instance;
    }

    private List<string> BuildArgs(ServerKind kind, int port)
    {
        var a = new List<string>();
        if (kind == ServerKind.Coder)
        {
            a.AddRange(["-m", Environment.ExpandEnvironmentVariables(_s.ModelPath),
                "--jinja", "-c", _s.ContextSize.ToString(), "-np", "1",
                "-ngl", _s.GpuLayers.ToString(), "-fa", "on", "-t", _s.Threads.ToString()]);
            if (_s.CpuMoeLayers > 0) a.AddRange(["--n-cpu-moe", _s.CpuMoeLayers.ToString()]);
        }
        else
        {
            a.AddRange(["-m", Environment.ExpandEnvironmentVariables(_s.VisionModelPath),
                "--mmproj", Environment.ExpandEnvironmentVariables(_s.VisionMmprojPath),
                "--jinja", "-c", _s.VisionContextSize.ToString(), "-np", "1",
                "-ngl", _s.VisionGpuLayers.ToString(), "-fa", "on", "-t", _s.Threads.ToString()]);
        }

        a.AddRange(["--host", "127.0.0.1", "--port", port.ToString()]);
        if (kind == ServerKind.Coder && !string.IsNullOrWhiteSpace(_s.ExtraServerArgs))
            a.AddRange(_s.ExtraServerArgs.Split(' ', StringSplitOptions.RemoveEmptyEntries));
        return a;
    }

    private async Task WaitReadyAsync(ServerKind kind, Instance instance, string url, CancellationToken cancellationToken)
    {
        var started = DateTime.UtcNow;
        var deadline = started.AddSeconds(Math.Max(30, _s.StartTimeoutSeconds));

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (instance.Process.HasExited)
                throw new InvalidOperationException($"llama-server ({kind}) exited with code {instance.Process.ExitCode} while starting.\n{instance.Tail()}");

            if (await IsHealthyAsync(url, cancellationToken))
            {
                logger.LogInformation("llama-server ({Kind}) ready after {Seconds:F0}s", kind, (DateTime.UtcNow - started).TotalSeconds);
                return;
            }

            if (DateTime.UtcNow > deadline)
                throw new TimeoutException($"llama-server ({kind}) did not become ready within {_s.StartTimeoutSeconds}s.\n{instance.Tail()}");

            await Task.Delay(500, cancellationToken);
        }
    }

    private async Task<bool> IsHealthyAsync(string url, CancellationToken cancellationToken)
    {
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            cts.CancelAfter(TimeSpan.FromSeconds(2));
            using var response = await httpFactory.CreateClient("llama").GetAsync(url.TrimEnd('/') + "/health", cts.Token);
            return response.IsSuccessStatusCode;
        }
        catch (HttpRequestException)
        {
            return false;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return false;
        }
    }

    private string UrlOf(ServerKind kind) => kind == ServerKind.Coder ? _s.ServerUrl : _s.VisionServerUrl;

    private void StopCore(ServerKind kind)
    {
        if (!_running.Remove(kind, out var instance)) return;
        try
        {
            if (!instance.Process.HasExited)
            {
                instance.Process.Kill(entireProcessTree: true);
                instance.Process.WaitForExit(5000);
            }
        }
        catch (Exception ex)
        {
            logger.LogWarning(ex, "Failed to stop llama-server ({Kind})", kind);
        }
        instance.Dispose();
        logger.LogInformation("llama-server ({Kind}) stopped", kind);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _idleTimer?.Dispose();
        try
        {
            _lock.Wait(TimeSpan.FromSeconds(5));
            foreach (var kind in _running.Keys.ToList()) StopCore(kind);
        }
        catch (Exception ex)
        {
            logger.LogWarning(ex, "Error while stopping llama-server on shutdown");
        }
    }

    private sealed class Instance(Process process, StreamWriter log) : IDisposable
    {
        private readonly Queue<string> _tail = new();
        public Process Process { get; } = process;
        public ChildProcessJob? Job { get; set; }

        public void Pump(string? line)
        {
            if (line is null) return;
            lock (_tail)
            {
                try { log.WriteLine(line); } catch { }
                _tail.Enqueue(line);
                while (_tail.Count > 25) _tail.Dequeue();
            }
        }

        public string Tail()
        {
            lock (_tail) return "Last server output:\n" + string.Join('\n', _tail);
        }

        public void Dispose()
        {
            Job?.Dispose();
            lock (_tail)
            {
                try { log.Dispose(); } catch { }
            }
            try { Process.Dispose(); } catch { }
        }
    }
}