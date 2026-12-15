using System.Windows;
using System.Windows.Media;

namespace ADsum.Desktop.Design;

/// <summary>One drawing surface, with no animation loop or idle timer.</summary>
public sealed class Waveform : FrameworkElement
{
    private const int Capacity = 160;
    private static readonly Brush[] Ink = Enumerable.Range(0, Capacity).Select(CreateBrush).ToArray();
    private readonly double[] _history = new double[Capacity];
    private readonly DrawingVisual _bars = new();
    private int _next;
    private int _repeated;
    private bool _active;

    public Waveform()
    {
        AddVisualChild(_bars);
        SizeChanged += (_, _) => DrawBars();
    }

    protected override int VisualChildrenCount => 1;
    protected override Visual GetVisualChild(int index) =>
        index == 0 ? _bars : throw new ArgumentOutOfRangeException(nameof(index));

    public void Push(double level)
    {
        var sample = Math.Clamp(level, 0, 1);
        if (_active && sample == _history[(_next + Capacity - 1) % Capacity])
        {
            // Once the history is uniform, silence needs no new drawing.
            if (_repeated >= Capacity) return;
            _repeated++;
        }
        else _repeated = 1;
        _active = true;
        _history[_next] = sample;
        _next = (_next + 1) % Capacity;
        if (_repeated <= VisibleBars) DrawBars();
    }

    public void Reset()
    {
        _active = false;
        _repeated = _next = 0;
        Array.Clear(_history);
        DrawBars();
    }

    private int VisibleBars => Math.Clamp((int)(ActualWidth / 5.2), 2, Capacity);

    // Replacing only the drawing keeps meter ticks out of WPF's layout pass.
    private void DrawBars()
    {
        if (ActualWidth <= 0 || ActualHeight <= 0) return;
        using var dc = _bars.RenderOpen();
        var count = VisibleBars;
        var step = ActualWidth / count;
        var width = Math.Min(3.2, step * 0.63);
        for (var index = 0; index < count; index++)
        {
            var t = (double)index / (count - 1);
            // The idle brand motif is replaced entirely by measured levels
            // as soon as capture starts. Silence renders as a flat baseline.
            var amplitude = _active
                ? _history[(_next + Capacity - count + index) % Capacity]
                : Motif(t, index);
            var height = Math.Max(3, amplitude * ActualHeight);
            var x = (index + 0.5) * step - width / 2;
            dc.DrawRoundedRectangle(Ink[(int)(t * (Capacity - 1))], null,
                new Rect(x, (ActualHeight - height) / 2, width, height), width / 2, width / 2);
        }
    }

    private static double Motif(double t, int index)
    {
        static double Pulse(double x, double spread) => Math.Exp(-x * x / spread);
        var shape = 0.28 * Pulse(t - 0.13, 0.0025) + 0.7 * Pulse(t - 0.29, 0.0032) +
                    0.4 * Pulse(t - 0.41, 0.0014) + Pulse(t - 0.53, 0.0028) +
                    0.63 * Pulse(t - 0.68, 0.0024) + 0.37 * Pulse(t - 0.82, 0.003);
        return (0.055 + shape) * (0.33 + 0.49 * Math.Abs(Math.Sin(index * 2.01)) + 0.15 * Math.Cos(index * 0.74));
    }

    private static Brush CreateBrush(int index)
    {
        Color[] colors = [Color.FromRgb(89, 205, 255), Color.FromRgb(124, 149, 255),
            Color.FromRgb(183, 142, 255), Color.FromRgb(247, 158, 219)];
        var t = (double)index * (colors.Length - 1) / (Capacity - 1);
        var start = Math.Min((int)t, colors.Length - 2);
        var a = colors[start];
        var b = colors[start + 1];
        byte Blend(byte first, byte last) => (byte)(first + (last - first) * (t - start));
        var brush = new SolidColorBrush(Color.FromRgb(Blend(a.R, b.R), Blend(a.G, b.G), Blend(a.B, b.B)));
        brush.Freeze();
        return brush;
    }
}
