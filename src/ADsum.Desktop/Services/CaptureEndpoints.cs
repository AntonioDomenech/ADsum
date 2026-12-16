using NAudio.CoreAudioApi;
using NAudio.CoreAudioApi.Interfaces;
using NAudio.Wave;

namespace ADsum.Desktop.Services;

internal interface ICaptureEndpoints
{
    IReadOnlyList<AudioDeviceInfo> List(bool microphone);
    IWaveIn Open(bool microphone, string id);
    IDisposable Watch(Action changed);
}

internal sealed class CaptureEndpoints : ICaptureEndpoints
{
    private readonly AudioDeviceService _devices = new();

    public IReadOnlyList<AudioDeviceInfo> List(bool microphone) =>
        microphone ? _devices.GetMicrophones() : _devices.GetRenderDevices();

    public IWaveIn Open(bool microphone, string id)
    {
        using var device = microphone ? _devices.GetMicrophone(id) : _devices.GetRenderDevice(id);
        return microphone ? new WasapiCapture(device) : new WasapiLoopbackCapture(device);
    }

    public IDisposable Watch(Action changed) => new Notifications(changed);

    // Windows forbids blocking, releasing endpoints and unregistering in
    // these callbacks. Only wake the recording's background routing thread.
    private sealed class Notifications : IMMNotificationClient, IDisposable
    {
        private readonly MMDeviceEnumerator _enumerator = new();
        private readonly Action _changed;

        internal Notifications(Action changed)
        {
            _changed = changed;
            try { _enumerator.RegisterEndpointNotificationCallback(this); }
            catch { _enumerator.Dispose(); throw; }
        }

        public void OnDeviceStateChanged(string id, DeviceState state) => _changed();
        public void OnDeviceAdded(string id) => _changed();
        public void OnDeviceRemoved(string id) => _changed();
        public void OnDefaultDeviceChanged(DataFlow flow, Role role, string id) => _changed();
        public void OnPropertyValueChanged(string id, PropertyKey property) { }

        public void Dispose()
        {
            try { _enumerator.UnregisterEndpointNotificationCallback(this); }
            finally { _enumerator.Dispose(); }
        }
    }
}