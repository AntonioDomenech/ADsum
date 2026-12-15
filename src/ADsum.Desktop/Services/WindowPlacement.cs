using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;

namespace ADsum.Desktop.Services;

internal static class WindowPlacement
{
    public static void FitToCurrentWorkArea(Window window)
    {
        var handle = new WindowInteropHelper(window).Handle;
        var monitor = MonitorFromWindow(handle, 2);
        var info = new MonitorInfo { Size = Marshal.SizeOf<MonitorInfo>() };
        if (!GetMonitorInfo(monitor, ref info) || !GetWindowRect(handle, out var bounds)) return;
        var area = info.Work;
        var width = Math.Min(bounds.Right - bounds.Left, area.Right - area.Left);
        var height = Math.Min(bounds.Bottom - bounds.Top, area.Bottom - area.Top);
        var dpi = VisualTreeHelper.GetDpi(window);
        window.MinWidth = Math.Min(window.MinWidth, width / dpi.DpiScaleX);
        window.MinHeight = Math.Min(window.MinHeight, height / dpi.DpiScaleY);
        var left = Math.Clamp(bounds.Left, area.Left, area.Right - width);
        var top = Math.Clamp(bounds.Top, area.Top, area.Bottom - height);
        // Work-area coordinates are physical pixels and exclude the taskbar.
        SetWindowPos(handle, 0, left, top, width, height, 0x0014);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)]
    private struct MonitorInfo { public int Size; public NativeRect Monitor, Work; public uint Flags; }
    [DllImport("user32.dll")] private static extern nint MonitorFromWindow(nint window, uint flags);
    [DllImport("user32.dll", CharSet = CharSet.Auto)] private static extern bool GetMonitorInfo(nint monitor, ref MonitorInfo info);
    [DllImport("user32.dll")] private static extern bool GetWindowRect(nint window, out NativeRect rectangle);
    [DllImport("user32.dll")] private static extern bool SetWindowPos(nint window, nint after, int x, int y, int width, int height, uint flags);
}
