namespace ADsum.Desktop.Services;

/// <summary>
/// Keeps recording and local speech work inside one ADsum 4 process.
///
/// The named mutex is deliberately used only as a kernel-object existence
/// marker. It is never acquired, so there is no thread-affine ownership to
/// release after asynchronous WPF startup work.
/// </summary>
internal sealed class SingleInstanceMarker : IDisposable
{
    private const string InstanceName =
        "ADsum4.Desktop.RecordingAndMoss.EF328B51-7A7E-4F85-BD7A-0C920B997086";

    private Mutex? _marker;

    private SingleInstanceMarker(Mutex marker)
    {
        _marker = marker;
    }

    public static SingleInstanceMarker? TryCreate()
    {
        var options = new NamedWaitHandleOptions
        {
            CurrentUserOnly = true,
            CurrentSessionOnly = true
        };
        var marker = new Mutex(
            initiallyOwned: false,
            InstanceName,
            options,
            out var createdNew);

        if (!createdNew)
        {
            marker.Dispose();
            return null;
        }

        return new SingleInstanceMarker(marker);
    }

    public void Dispose()
    {
        Interlocked.Exchange(ref _marker, null)?.Dispose();
    }
}
