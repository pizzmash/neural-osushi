using System.Diagnostics;
using System.Drawing.Imaging;
using System.Security.Cryptography;
using System.Text.Json;

internal static partial class Program
{
    private static Keys KitchenAction(Bitmap frame)
    {
        Color At(int x,int y) => frame.GetPixel(x * frame.Width / 1280, y * frame.Height / 720);
        bool Tuna(Color c) => c.R > 145 && c.R > 2*c.G && c.R > 1.8*c.B && c.G < 150;
        bool Cursor(int left, int top, int right, int bottom)
        {
            for (int y=top; y < bottom; y+=4)
            for (int x=left; x < right; x+=4)
            {
                Color c = At(x,y);
                if (c.G > 205 && c.R < 195 && c.B < 65 && c.G-c.R > 55) return true;
            }
            return false;
        }
        bool readyFillets = new[] { 441, 485, 530, 577, 624 }.Any(y =>
            new[] {145,235}.Any(x => Tuna(At(x,y))));
        if (!readyFillets && Cursor(65,400,110,437)) return Keys.Up;
        if (readyFillets && Cursor(90,246,1190,278)) return Keys.Down;
        if (readyFillets && Cursor(310,400,353,431) && Tuna(At(591,550)) && !Tuna(At(173,313)))
            return Keys.X;
        return Keys.Z;
    }

    private static int RunPilot(string exe, string folder, bool cook)
    {
        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
        var managed = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(exe))!, "Make_it_Sushi_Data", "Managed", "Assembly-CSharp.dll");
        var hash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(managed)));
        if (hash != "0CA8C92A52DBAE64112C642F240E2A41939A3070AF41FB7D426A92A934C2D261")
            throw new InvalidDataException("Research build required.");
        using var game = Process.GetProcessesByName("Make_it_Sushi").Single(x =>
            string.Equals(x.MainModule!.FileName, Path.GetFullPath(exe), StringComparison.OrdinalIgnoreCase));
        var hwnd = game.MainWindowHandle;
        Check(game, hwnd);
        if (GetForegroundWindow() != hwnd)
        {
            SetForegroundWindow(hwnd);
            Thread.Sleep(200);
            if (GetForegroundWindow() != hwnd) throw new InvalidOperationException("Focus the research window first.");
        }
        if (Directory.Exists(folder)) throw new IOException("Use a new trace directory.");
        Directory.CreateDirectory(folder);
        using var trace = new StreamWriter(Path.Combine(folder, "trace.jsonl")) { AutoFlush = true };
        var time = Stopwatch.StartNew();
        int step = 0;
        while (time.Elapsed.TotalSeconds < 185)
        {
            Check(game, hwnd);
            if (GetForegroundWindow() != hwnd || GetAsyncKeyState(0x77) < 0)
            {
                Console.WriteLine("Stopped by focus change or F8.");
                return 3;
            }
            using var frame = Capture(hwnd);
            Color Pixel(int x, int y) => frame.GetPixel(x * frame.Width / 1280, y * frame.Height / 720);
            bool Purple(Color c) => Math.Abs(c.R - 128) < 8 && Math.Abs(c.G - 44) < 8 && Math.Abs(c.B - 133) < 8;
            bool hud = Purple(Pixel(1130,35)) && Purple(Pixel(1110,27)) && Purple(Pixel(1130,55));
            if (!hud || step % 12 == 0) frame.Save(Path.Combine(folder, $"{step:D5}.png"), ImageFormat.Png);
            if (!hud) { Console.WriteLine("HUD lost. No input."); break; }
            var key = cook ? KitchenAction(frame) : Keys.Z;
            if (GetForegroundWindow() != hwnd || new[] { 0x10, 0x11, 0x12, 0x5b, 0x5c, (int)key, 0x77 }.Any(k => GetAsyncKeyState(k) < 0))
            {
                Console.WriteLine("Stopped by focus change or held key.");
                return 3;
            }
            double at = time.Elapsed.TotalMilliseconds;
            ushort scan = (ushort)MapVirtualKeyW((uint)key, 0);
            uint flags = key is Keys.Down or Keys.Up ? 9u : 8u;
            Emit(scan, flags);
            try { Thread.Sleep(65); }
            finally { Emit(scan, flags | 2u); }
            trace.WriteLine(JsonSerializer.Serialize(new { step, at, action = key.ToString(), hud }));
            step++;
            Thread.Sleep(160);
        }
        Console.WriteLine($"{step} presses in {time.Elapsed.TotalSeconds:F2} seconds. Trace: {folder}");
        return 0;
    }
}
