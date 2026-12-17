using System.Diagnostics;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class Program
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] static extern bool GetClientRect(nint hwnd, out Rect rect);
    [DllImport("user32.dll")] static extern bool PrintWindow(nint hwnd, nint dc, uint flags);
    [DllImport("user32.dll")] static extern bool IsIconic(nint hwnd);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(nint hwnd, out uint pid);
    [StructLayout(LayoutKind.Sequential)]
    private struct KeyboardInput { public ushort Key, Scan; public uint Flags, Time; public nuint Extra; }
    [StructLayout(LayoutKind.Explicit, Size = 32)]
    private struct InputData { [FieldOffset(0)] public KeyboardInput Keyboard; }
    [StructLayout(LayoutKind.Sequential)]
    private struct Input { public uint Type; public InputData Data; }
    [DllImport("user32.dll")] static extern uint SendInput(uint count, Input[] inputs, int size);
    [DllImport("user32.dll")] static extern short GetAsyncKeyState(int key);

    private static void Emit(ushort scan, uint flags)
    {
        var input = new Input { Type = 1, Data = new InputData { Keyboard = new KeyboardInput { Scan = scan, Flags = flags } } };
        if (SendInput(1, new[] { input }, Marshal.SizeOf<Input>()) != 1)
            throw new InvalidOperationException("Keyboard event failed.");
    }
    [DllImport("user32.dll")] static extern uint MapVirtualKeyW(uint code, uint mapType);
    [DllImport("user32.dll")] static extern nint GetForegroundWindow();

    [DllImport("user32.dll")] static extern bool SetForegroundWindow(nint hwnd);

    private static void Check(Process game, nint hwnd)
    {
        GetWindowThreadProcessId(hwnd, out var owner);
        if (game.HasExited || hwnd == 0 || owner != game.Id || IsIconic(hwnd))
            throw new InvalidOperationException("Game window missing, replaced or minimized.");
    }
    private static int Main(string[] args)
    {
        if (args.Length == 3 && args[1] is "pilot" or "cook") return RunPilot(args[0], args[2], args[1] == "cook");
        if (args.Length < 2 || args.Length > 3 || args[1] is not ("observe" or "tap"))
        {
            Console.Error.WriteLine("Live <installed exe> observe [png] | tap <Escape|Enter|Space|Up|Down|Left|Right|Z|X>");
            return 2;
        }
        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
        var path = Path.GetFullPath(args[0]);
        using var game = Process.GetProcessesByName("Make_it_Sushi")
            .Single(p => string.Equals(path, p.MainModule!.FileName, StringComparison.OrdinalIgnoreCase));
        nint hwnd = game.MainWindowHandle;
        Check(game, hwnd);
        if (args[1] == "tap")
        {
            if (args.Length != 3 || args[2] is not ("C" or "Escape" or "Enter" or "Space" or "Up" or "Down" or "Left" or "Right" or "Z" or "X"))
                throw new ArgumentException("One supported key required.");
            if (GetForegroundWindow() != hwnd)
            {
                SetForegroundWindow(hwnd);
                Thread.Sleep(200);
            }
            if (GetForegroundWindow() != hwnd) throw new InvalidOperationException("Game is not foreground.");
            uint key = (uint)Enum.Parse<Keys>(args[2]);
            if (!Environment.Is64BitProcess) throw new PlatformNotSupportedException("Use x64.");
            if (new[] { 0x10, 0x11, 0x12, 0x5b, 0x5c, (int)key }.Any(k => GetAsyncKeyState(k) < 0))
                throw new InvalidOperationException("A modifier or target key is held.");
            ushort scan = (ushort)MapVirtualKeyW(key, 0);
            uint flags = args[2] is "Up" or "Down" or "Left" or "Right" ? 9u : 8u;
            Check(game, hwnd);
            if (GetForegroundWindow() != hwnd) throw new InvalidOperationException("Focus changed.");
            Emit(scan, flags);
            try { Thread.Sleep(65); }
            finally { Emit(scan, flags | 2u); }
            Console.WriteLine("One scan-code key pair sent. Verify the next observation.");
            return 0;
        }
        var clock = Stopwatch.StartNew();
        using var frame = Capture(hwnd);
        var captureMs = clock.Elapsed.TotalMilliseconds;
        using var reduced = new Bitmap(frame, 32, 18);
        var rgb = new List<int>();
        for (int y = 0; y < reduced.Height; y++)
            for (int x = 0; x < reduced.Width; x++)
                rgb.Add(reduced.GetPixel(x, y).ToArgb() & 0xffffff);
        if (rgb.Distinct().Count() < 3) throw new InvalidOperationException("Uniform capture.");
        if (args.Length == 3) frame.Save(args[2], ImageFormat.Png);
        Console.WriteLine(JsonSerializer.Serialize(new { pid = game.Id, width = frame.Width, height = frame.Height,
            captureMs, foreground = GetForegroundWindow() == hwnd, observationWidth = 32, observationHeight = 18, rgb }));
        return 0;
    }
    private static Bitmap Capture(nint hwnd)
    {
        if (!GetClientRect(hwnd, out var rect) || rect.Right <= 0 || rect.Bottom <= 0)
            throw new InvalidOperationException("Empty client area.");
        var frame = new Bitmap(rect.Right, rect.Bottom, PixelFormat.Format32bppRgb);
        using (var graphics = Graphics.FromImage(frame))
        {
            var dc = graphics.GetHdc();
            try { if (!PrintWindow(hwnd, dc, 3)) throw new InvalidOperationException("Capture failed."); }
            finally { graphics.ReleaseHdc(dc); }
        }
        return frame;
    }
}
