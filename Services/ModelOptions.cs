namespace ai_agent.Services;

public sealed class ModelOptions
{
    // ---- how the backend talks to llama-server -----------------------------
    public string ServerUrl { get; set; } = "http://127.0.0.1:8090";
    public string VisionServerUrl { get; set; } = "http://127.0.0.1:8091";

    // ---- automatic start/stop of llama-server ------------------------------
    /// <summary>true: the backend starts and stops llama-server itself. false: you run start-*.bat by hand.</summary>
    public bool ManageServers { get; set; } = true;
    /// <summary>Start the coder model when the backend starts, so the first request is fast.</summary>
    public bool PreloadCoder { get; set; } = true;
    /// <summary>Keep only one model loaded at a time (needed for small VRAM).</summary>
    public bool ExclusiveServers { get; set; } = true;
    public string ServerExePath { get; set; } = @"C:\llama\gllama-server.exe";
    public string ModelPath { get; set; } = @"E:\AI_Models\codingmodel\Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf";
    public string VisionModelPath { get; set; } = @"E:\AI_Models\codingmodel\Qwen3-VL-4B-Instruct-UD-Q4_K_XL.gguf";
    public string VisionMmprojPath { get; set; } = @"E:\AI_Models\codingmodel\mmproj-F32.gguf";
    public int GpuLayers { get; set; } = 99;
    /// <summary>MoE expert layers kept in system RAM (llama.cpp --n-cpu-moe). 48 = all experts on CPU, 0 = off.</summary>
    public int CpuMoeLayers { get; set; } = 48;
    public int VisionGpuLayers { get; set; } = 99;
    public int VisionContextSize { get; set; } = 8192;
    public int Threads { get; set; } = 6;
    public int IdleMinutes { get; set; } = 15;
    public int StartTimeoutSeconds { get; set; } = 300;
    public string ExtraServerArgs { get; set; } = "";

    // ---- prompt budget -----------------------------------------------------
    /// <summary>Used as llama-server -c. Must match what the server runs with.</summary>
    public int ContextSize { get; set; } = 16384;
    public int MaxOutputTokens { get; set; } = 4096;
    public int VisionMaxOutputTokens { get; set; } = 2048;
    public int RecentMessages { get; set; } = 24;
    public int ToolResultMaxChars { get; set; } = 12000;
    public float Temperature { get; set; } = 0.2f;

    /// <summary>Max number of different files one request may change (0 = unlimited). The user can say "continue" to allow more.</summary>
    public int MaxFileChangesPerRequest { get; set; } = 4;
}

public sealed class InferenceGate
{
    public SemaphoreSlim Semaphore { get; } = new(1, 1);
}