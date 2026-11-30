using ai_agent.Services;
using Microsoft.Extensions.FileProviders;

var builder = WebApplication.CreateBuilder(args);

var urls = builder.Configuration["Urls"];
builder.WebHost.UseUrls(string.IsNullOrWhiteSpace(urls) ? "http://127.0.0.1:5000" : urls);

builder.Services.Configure<ModelOptions>(builder.Configuration.GetSection("Model"));
builder.Services.AddHttpClient("llama", client => client.Timeout = Timeout.InfiniteTimeSpan);
builder.Services.AddSingleton<LlamaServerManager>();
builder.Services.AddSingleton<VisionReportCache>();
builder.Services.AddSingleton<LocalModelClient>();
builder.Services.AddSingleton<VisionClient>();
builder.Services.AddSingleton<ConversationContext>();
builder.Services.AddSingleton<InferenceGate>();
builder.Services.AddSingleton<WorkspaceToolRunner>();
builder.Services.AddControllers();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();
builder.Services.AddCors(options => options.AddDefaultPolicy(policy => policy
    .AllowAnyOrigin()
    .AllowAnyHeader()
    .AllowAnyMethod()));

var app = builder.Build();

var servers = app.Services.GetRequiredService<LlamaServerManager>();
app.Lifetime.ApplicationStopping.Register(servers.Dispose);

var modelOptions = builder.Configuration.GetSection("Model").Get<ModelOptions>() ?? new ModelOptions();
if (modelOptions.ManageServers && modelOptions.PreloadCoder)
{
    app.Lifetime.ApplicationStarted.Register(() => _ = Task.Run(async () =>
    {
        try
        {
            await servers.EnsureAsync(ServerKind.Coder, CancellationToken.None);
            servers.ScheduleIdleStop();
        }
        catch (Exception exception)
        {
            app.Logger.LogError(exception, "Could not preload the coder model");
        }
    }));
}

if (app.Environment.IsDevelopment())
{
    app.UseSwagger();
    app.UseSwaggerUI();
}

app.UseCors();

app.Use(async (context, next) =>
{
    try
    {
        await next();
    }
    catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
    {
        app.Logger.LogWarning(exception, "File access failed while handling {Path}", context.Request.Path);
        if (context.Response.HasStarted)
        {
            context.Abort();
        }
        else
        {
            context.Response.Clear();
            context.Response.StatusCode = StatusCodes.Status503ServiceUnavailable;
            await context.Response.WriteAsync("File temporarily unavailable.", context.RequestAborted);
        }
    }
});

if (!string.IsNullOrWhiteSpace(app.Environment.WebRootPath) && Directory.Exists(app.Environment.WebRootPath))
{
    app.UseStaticFiles();
}

var previewDirectory = builder.Configuration["StaticFiles:PreviewDirectory"];
if (!string.IsNullOrWhiteSpace(previewDirectory))
{
    try
    {
        var path = Path.GetFullPath(previewDirectory, app.Environment.ContentRootPath);
        if (Directory.Exists(path))
        {
            app.UseStaticFiles(new StaticFileOptions
            {
                FileProvider = new PhysicalFileProvider(path),
                RequestPath = "/preview"
            });
        }
        else
        {
            app.Logger.LogWarning("Preview directory does not exist: {Path}", path);
        }
    }
    catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
    {
        app.Logger.LogWarning(exception, "Unable to configure the preview directory");
    }
}

app.MapControllers();
app.Run();