using NAudio.CoreAudioApi;

namespace ADsum.Desktop.Services;

public sealed class AudioDeviceService
{
    // An empty ID resolves at capture time, never to the device seen at launch.
    internal const string FollowWindows = "";
    internal static IReadOnlyList<AudioDeviceInfo> OutputChoices(IReadOnlyList<AudioDeviceInfo> devices) =>
        [new(FollowWindows, "Automatic (follow Windows)", true, null),
         .. devices.Select(d => d with { IsDefault = false,
             Name = d.Name.EndsWith(" (default)", StringComparison.Ordinal) ? d.Name[..^10] : d.Name })];

    public IReadOnlyList<AudioDeviceInfo> GetMicrophones() => GetDevices(DataFlow.Capture);

    public IReadOnlyList<AudioDeviceInfo> GetRenderDevices() => GetDevices(DataFlow.Render);

    public MMDevice GetMicrophone(string id) => GetDevice(DataFlow.Capture, id);

    public MMDevice GetRenderDevice(string id) => GetDevice(DataFlow.Render, id);

    private static IReadOnlyList<AudioDeviceInfo> GetDevices(DataFlow flow)
    {
        using var enumerator = new MMDeviceEnumerator();
        var defaultId = TryGetDefaultId(enumerator, flow);
        var devices = new List<AudioDeviceInfo>();
        foreach (var device in enumerator.EnumerateAudioEndPoints(flow, DeviceState.Active))
        {
            using (device)
            {
                // Both properties go through Windows COM. Resolve each only once.
                var id = device.ID;
                var name = CleanName(device.FriendlyName);
                var isDefault = id == defaultId;
                devices.Add(new AudioDeviceInfo(id, isDefault ? $"{name} (default)" : name,
                    isDefault, BluetoothWarning(name, flow)));
            }
        }
        return devices;
    }

    private static MMDevice GetDevice(DataFlow flow, string id)
    {
        using var enumerator = new MMDeviceEnumerator();
        if (string.IsNullOrWhiteSpace(id))
        {
            return enumerator.GetDefaultAudioEndpoint(flow, Role.Multimedia);
        }

        return enumerator.GetDevice(id);
    }

    private static string? TryGetDefaultId(MMDeviceEnumerator enumerator, DataFlow flow)
    {
        try
        {
            using var device = enumerator.GetDefaultAudioEndpoint(flow, Role.Multimedia);
            return device.ID;
        }
        catch
        {
            return null;
        }
    }

    private static string CleanName(string value) => string.Join(" ", value.Split(default(string[]), StringSplitOptions.RemoveEmptyEntries));

    private static string? BluetoothWarning(string name, DataFlow flow)
    {
        var lower = name.ToLowerInvariant();
        if (lower.Contains("headset") || lower.Contains("hands-free"))
        {
            return "If headset audio loses quality in hands-free mode, try a separate microphone.";
        }
        if (flow == DataFlow.Render && (lower.Contains("buds") || lower.Contains("bluetooth")))
        {
            return "Confirm this is the output device you are listening through before recording.";
        }
        return null;
    }
}
