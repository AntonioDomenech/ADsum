using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;

namespace ADsum.Desktop.Services;

public static class ScreenCaptureService
{
    public static bool IsSelecting { get; private set; }

    public static async Task<BitmapSource?> SelectRegionAsync(Window owner)
    {
        if (IsSelecting) return null;
        IsSelecting = true;
        var windows = new List<Window>();
        var previousState = owner.WindowState;
        // Floating captions intentionally have no owner. Hide them as well
        // so the user's selected region cannot include the meeting overlay.
        var captions = Application.Current.Windows.OfType<CaptionsWindow>().Where(window => window.IsVisible).ToArray();
        try
        {
            foreach (var caption in captions) caption.Hide();
            owner.Hide();
            await Task.Delay(200);
            var screens = new List<NativeRect>();
            MonitorCallback callback = (nint monitor, nint dc, ref NativeRect bounds, nint data) => { screens.Add(bounds); return true; };
            if (!EnumDisplayMonitors(0, 0, callback, 0) || screens.Count == 0)
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Unable to find a screen to capture.");

            // Capture before showing any overlay, so the selection UI cannot appear in the PNG.
            var snapshots = screens.Select(bounds => (bounds, image: Capture(bounds))).ToList();
            var completion = new TaskCompletionSource<BitmapSource?>();
            foreach (var (bounds, image) in snapshots)
            {
                var window = new RegionWindow(bounds, image, result => completion.TrySetResult(result),
                    () => { foreach (var selector in windows.OfType<RegionWindow>()) selector.ResetSelection(); });
                windows.Add(window);
                window.Show();
            }
            windows[0].Activate();
            return await completion.Task;
        }
        finally
        {
            try
            {
                foreach (var window in windows) window.Close();
                owner.Show();
                owner.WindowState = previousState;
                foreach (var caption in captions)
                    if (Application.Current.Windows.OfType<CaptionsWindow>().Contains(caption)) caption.Show();
                owner.Activate();
            }
            finally { IsSelecting = false; }
        }
    }

    public static Int32Rect SelectionPixels(Point start, Point end, Size display, int pixelWidth, int pixelHeight)
    {
        var left = Math.Clamp((int)Math.Floor(Math.Min(start.X, end.X) / display.Width * pixelWidth), 0, pixelWidth);
        var top = Math.Clamp((int)Math.Floor(Math.Min(start.Y, end.Y) / display.Height * pixelHeight), 0, pixelHeight);
        var right = Math.Clamp((int)Math.Ceiling(Math.Max(start.X, end.X) / display.Width * pixelWidth), left, pixelWidth);
        var bottom = Math.Clamp((int)Math.Ceiling(Math.Max(start.Y, end.Y) / display.Height * pixelHeight), top, pixelHeight);
        return new Int32Rect(left, top, right - left, bottom - top);
    }

    private sealed class RegionWindow : Window
    {
        private const string Instructions = "Drag to select a rectangle. Only your selected area will be saved.";
        private readonly BitmapSource _image;
        private readonly Action<BitmapSource?> _complete;
        private readonly Canvas _canvas = new() { Background = Brushes.Transparent };
        private readonly System.Windows.Shapes.Path _shade = new()
        {
            Fill = new SolidColorBrush(Color.FromArgb(150, 0, 0, 0)), IsHitTestVisible = false
        };
        private readonly Rectangle _outline = new()
        {
            Stroke = new SolidColorBrush(Color.FromRgb(24, 221, 208)), StrokeThickness = 3,
            Visibility = Visibility.Hidden, IsHitTestVisible = false
        };
        private readonly TextBlock _instructions = new()
        {
            Text = Instructions, Foreground = Brushes.White, FontSize = 16, TextWrapping = TextWrapping.Wrap,
            VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 16, 0)
        };
        private readonly Button _save = new()
        {
            Content = "Save selected area", IsEnabled = false, MinWidth = 156,
            Background = new SolidColorBrush(Color.FromRgb(91, 69, 220)), Foreground = Brushes.White,
            Margin = new Thickness(0, 0, 8, 0), Cursor = Cursors.Arrow
        };
        private Point? _start;
        private Int32Rect? _selected;

        public RegionWindow(NativeRect bounds, BitmapSource image, Action<BitmapSource?> complete, Action beginSelection)
        {
            _image = image;
            _complete = complete;
            Title = "ADsum screenshot selection";
            WindowStyle = WindowStyle.None;
            ResizeMode = ResizeMode.NoResize;
            ShowInTaskbar = true;
            Topmost = true;
            Cursor = Cursors.Cross;
            Background = Brushes.Black;
            _canvas.Children.Add(_outline);
            var grid = new Grid();
            grid.Children.Add(new Image { Source = image, Stretch = Stretch.Fill, IsHitTestVisible = false });
            grid.Children.Add(_shade);
            grid.Children.Add(_canvas);
            var cancel = new Button { Content = "Cancel (Esc)", Cursor = Cursors.Arrow };
            cancel.Click += (_, _) => complete(null);
            _save.Click += (_, _) => SaveSelection();
            var toolbar = new DockPanel { LastChildFill = true };
            DockPanel.SetDock(cancel, Dock.Right);
            toolbar.Children.Add(cancel);
            DockPanel.SetDock(_save, Dock.Right);
            toolbar.Children.Add(_save);
            toolbar.Children.Add(_instructions);
            grid.Children.Add(new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(28, 36, 48)), Padding = new Thickness(16),
                CornerRadius = new CornerRadius(8), HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Top, Margin = new Thickness(20), MaxWidth = 1100,
                Child = toolbar, Cursor = Cursors.Arrow
            });
            Content = grid;
            Loaded += (_, _) => SetWindowPos(new WindowInteropHelper(this).Handle, new nint(-1), bounds.Left, bounds.Top,
                bounds.Right - bounds.Left, bounds.Bottom - bounds.Top, 0x0040);
            _canvas.SizeChanged += (_, _) => ResetSelection();
            _canvas.MouseLeftButtonDown += (_, e) =>
            {
                beginSelection();
                _start = e.GetPosition(_canvas);
                _canvas.CaptureMouse();
                e.Handled = true;
            };
            _canvas.MouseMove += (_, e) =>
            {
                if (_start is { } from) UpdateRectangle(from, e.GetPosition(_canvas));
            };
            _canvas.MouseLeftButtonUp += (_, e) =>
            {
                if (_start is not { } from) return;
                UpdateRectangle(from, e.GetPosition(_canvas));
                _start = null;
                _canvas.ReleaseMouseCapture();
                if (_selected is { Width: >= 3, Height: >= 3 } rectangle)
                {
                    _save.IsEnabled = true;
                    _instructions.Text = $"Selected {rectangle.Width} × {rectangle.Height} pixels. Save this area, or drag again to change it.";
                }
                else ResetSelection();
                e.Handled = true;
            };
            PreviewKeyDown += (_, e) =>
            {
                if (e.Key == Key.Escape) { complete(null); e.Handled = true; }
                else if (e.Key == Key.Enter && _save.IsEnabled) { SaveSelection(); e.Handled = true; }
            };
            Closed += (_, _) => complete(null);
        }

        public void ResetSelection()
        {
            _start = null;
            _selected = null;
            _save.IsEnabled = false;
            _outline.Visibility = Visibility.Hidden;
            _instructions.Text = Instructions;
            _shade.Data = new RectangleGeometry(new Rect(0, 0, _canvas.ActualWidth, _canvas.ActualHeight));
        }

        private void UpdateRectangle(Point from, Point to)
        {
            var display = new Size(_canvas.ActualWidth, _canvas.ActualHeight);
            var rectangle = SelectionPixels(from, to, display, _image.PixelWidth, _image.PixelHeight);
            _selected = rectangle;
            // The undimmed region and saved PNG share the same pixel rectangle.
            var visible = new Rect(rectangle.X * display.Width / _image.PixelWidth,
                rectangle.Y * display.Height / _image.PixelHeight,
                rectangle.Width * display.Width / _image.PixelWidth,
                rectangle.Height * display.Height / _image.PixelHeight);
            Canvas.SetLeft(_outline, visible.Left);
            Canvas.SetTop(_outline, visible.Top);
            _outline.Width = visible.Width;
            _outline.Height = visible.Height;
            _outline.Visibility = Visibility.Visible;
            _shade.Data = new CombinedGeometry(GeometryCombineMode.Exclude,
                new RectangleGeometry(new Rect(new Point(), display)), new RectangleGeometry(visible));
            _instructions.Text = $"{rectangle.Width} × {rectangle.Height} pixels · Release to review your selection";
        }

        private void SaveSelection()
        {
            if (!_save.IsEnabled || _selected is not { Width: >= 3, Height: >= 3 } rectangle) return;
            var cropped = new CroppedBitmap(_image, rectangle);
            cropped.Freeze();
            _complete(cropped);
        }
    }

    private static BitmapSource Capture(NativeRect bounds)
    {
        var source = GetDC(0);
        if (source == 0) throw new Win32Exception(Marshal.GetLastWin32Error());
        nint target = 0, bitmap = 0, previous = 0;
        try
        {
            var width = bounds.Right - bounds.Left;
            var height = bounds.Bottom - bounds.Top;
            target = CreateCompatibleDC(source);
            bitmap = CreateCompatibleBitmap(source, width, height);
            if (target == 0 || bitmap == 0) throw new Win32Exception(Marshal.GetLastWin32Error());
            previous = SelectObject(target, bitmap);
            if (!BitBlt(target, 0, 0, width, height, source, bounds.Left, bounds.Top, 0x40CC0020))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Windows could not capture this screen.");
            var result = Imaging.CreateBitmapSourceFromHBitmap(bitmap, 0, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
            result.Freeze();
            return result;
        }
        finally
        {
            if (previous != 0) SelectObject(target, previous);
            if (bitmap != 0) DeleteObject(bitmap);
            if (target != 0) DeleteDC(target);
            ReleaseDC(0, source);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect { public int Left, Top, Right, Bottom; }
    private delegate bool MonitorCallback(nint monitor, nint dc, ref NativeRect bounds, nint data);
    [DllImport("user32.dll", SetLastError = true)] private static extern bool EnumDisplayMonitors(nint dc, nint clip, MonitorCallback callback, nint data);
    [DllImport("user32.dll", SetLastError = true)] private static extern nint GetDC(nint window);
    [DllImport("user32.dll")] private static extern int ReleaseDC(nint window, nint dc);
    [DllImport("user32.dll")] private static extern bool SetWindowPos(nint window, nint after, int x, int y, int width, int height, uint flags);
    [DllImport("gdi32.dll", SetLastError = true)] private static extern nint CreateCompatibleDC(nint dc);
    [DllImport("gdi32.dll", SetLastError = true)] private static extern nint CreateCompatibleBitmap(nint dc, int width, int height);
    [DllImport("gdi32.dll")] private static extern nint SelectObject(nint dc, nint obj);
    [DllImport("gdi32.dll", SetLastError = true)] private static extern bool BitBlt(nint dest, int x, int y, int width, int height, nint source, int sourceX, int sourceY, uint operation);
    [DllImport("gdi32.dll")] private static extern bool DeleteObject(nint obj);
    [DllImport("gdi32.dll")] private static extern bool DeleteDC(nint dc);
}
