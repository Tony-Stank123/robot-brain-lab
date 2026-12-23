// Robot Brain Lab for Windows: the window, the setup and the uninstaller in one small program.
//
// The setup file is this same program with the app's files stuck to its end. Without them, it opens
// the app: it starts the engine (Python, in the "engine" folder) and shows its page in a window
// drawn by WebView2, which is part of Windows 11.
//
// Compiled with the C# compiler that comes with Windows, so only C# 5 works here.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Robot Brain Lab")]
[assembly: AssemblyProduct("Robot Brain Lab")]
// build.py adds the version, which is the one in pyproject.toml

static class Names
{
    public const string App = "Robot Brain Lab";
    public const string Exe = "Robot Brain Lab.exe";
    public const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\RobotBrainLab";

    // What setup and the app put in the app's folder. Nothing else is ever deleted from it.
    public static readonly string[] Folders = { "engine", "training", "training.new", "tmp", "webview" };
    public static readonly string[] Files = {
        "Microsoft.Web.WebView2.Core.dll", "Microsoft.Web.WebView2.WinForms.dll", "WebView2Loader.dll",
        "training.txt", "files.txt", "LICENSES.txt", "log.txt", "log-before.txt", "window.txt", "running", "app.cab", Exe };

    public static string Home { get { return Path.GetDirectoryName(Application.ExecutablePath); } }

    // Your brains, worlds and training runs. Uninstalling keeps them.
    public static string Work
    {
        get
        {
            return Environment.GetEnvironmentVariable("ROBOTLAB_WORK")
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), App);
        }
    }
}

static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.ThreadException += delegate(object o, ThreadExceptionEventArgs e) { Oops(e.Exception); };
        List<string> given = new List<string>(args);
        int at = given.IndexOf("--dir");
        string dir = at >= 0 && at + 1 < given.Count ? Path.GetFullPath(given[at + 1]) : null;
        bool quiet = given.Contains("--quiet");
        try
        {
            if (given.Contains("--uninstall")) return Setup.Uninstall(dir, quiet);
            Payload payload = Payload.Find(Application.ExecutablePath);
            if (payload != null)
            {
                string target = dir ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RobotBrainLab");
                if (quiet) { Setup.Install(payload, target, dir == null, delegate { }); return 0; }
                Application.Run(new SetupWindow(payload, target, dir == null));
                return 0;
            }
            return OpenApp();
        }
        catch (Exception e)
        {
            if (quiet) { Console.Error.WriteLine(e); return 1; }
            MessageBox.Show(e.Message, Names.App, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    // A mistake in this program. Say so once, and write down what happened.
    static bool told;
    static void Oops(Exception e)
    {
        string log = Path.Combine(Path.GetTempPath(), "Robot Brain Lab problem.txt");
        try { File.AppendAllText(log, DateTime.Now.ToString("s") + " " + e + "\r\n"); } catch (Exception) { }
        if (told) return;
        told = true;
        MessageBox.Show("Something went wrong in this window. If it looks odd, close it and open it again.\n\nDetails are in " + log, Names.App, MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }

    // One window at a time. If the last one is still saving a training run, wait for it.
    static int OpenApp()
    {
        using (Mutex only = Setup.Mutex(Names.Home))
        {
            bool first;
            try { first = only.WaitOne(0); } catch (AbandonedMutexException) { first = true; }
            if (!first)
            {
                if (Native.ShowOther(Names.Home)) return 0;
                try { if (!only.WaitOne(90000)) return 1; } catch (AbandonedMutexException) { }
            }
            try { Application.Run(new AppWindow()); }
            finally { only.ReleaseMutex(); }
        }
        return 0;
    }
}

// The app's window. The page's bar is its title bar, and Windows' three buttons are drawn over it.

sealed class AppWindow : Form
{
    const int Bar = 46, Grip = 4;  // in the page's pixels: its bar, and the strip above it to resize the window by
    readonly Splash splash = new Splash();
    readonly WindowButtons buttons = new WindowButtons();
    readonly System.Windows.Forms.Timer redraw = new System.Windows.Forms.Timer { Interval = 1000 };
    readonly string placeFile = Path.Combine(Names.Home, "window.txt"), logFile = Path.Combine(Names.Home, "log.txt");
    WebView2 web;
    Engine engine;
    string theme = "dark";
    int training = -1;  // how far, in percent. -1 when nothing is training
    bool dim, drawn, putting, closing, closed;

    public AppWindow()
    {
        Text = Names.App;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleMode = AutoScaleMode.None;
        Controls.Add(buttons);
        Controls.Add(splash);
        Place();
        SetColors(theme);
        splash.Wait("Starting the simulation");
        Shown += async delegate { await Open(); };
        Resize += delegate { Arrange(); };
        Activated += delegate { buttons.Invalidate(); };
        Deactivate += delegate { buttons.Invalidate(); };
        FormClosing += OnClosing;
        // Twice in some 200 pictures of this window the buttons were missing, and nobody knows why. So they are drawn again now and then.
        redraw.Tick += delegate { if (WindowState != FormWindowState.Minimized) buttons.Invalidate(); };
        redraw.Start();
    }

    void SetColors(string name)
    {
        theme = name;
        Look look = Look.Named(name);
        splash.BackColor = look.Back;
        splash.Look = look;
        buttons.Look = dim ? look.Dimmed() : look;
        BackColor = buttons.BackColor = buttons.Look.Back;
        if (web != null) web.DefaultBackgroundColor = look.Back;
        Native.Frame(this, look);
        Invalidate(true);
    }

    void Place()
    {
        float k = Native.Scale(this);
        MinimumSize = new Size((int)(640 * k), (int)(480 * k));
        Rectangle screen = Screen.PrimaryScreen.WorkingArea;
        Size usual = new Size(Math.Min(screen.Width, Math.Max(screen.Width * 4 / 5, (int)(1200 * k))), screen.Height * 9 / 10);
        StartPosition = FormStartPosition.Manual;
        Put(new Rectangle(screen.X + (screen.Width - usual.Width) / 2, screen.Y + (screen.Height - usual.Height) / 2, usual.Width, usual.Height));
        try
        {
            string[] n = File.ReadAllText(placeFile).Split(' ');
            Rectangle last = new Rectangle(int.Parse(n[0]), int.Parse(n[1]), int.Parse(n[2]), int.Parse(n[3]));
            foreach (Screen s in Screen.AllScreens)
                if (Rectangle.Intersect(s.WorkingArea, last).Height > 200 && Rectangle.Intersect(s.WorkingArea, last).Width > 200)
                    Put(last);
            if (n[4] == "Maximized") WindowState = FormWindowState.Maximized;
            theme = n[5];
        }
        catch (Exception) { }  // first start, or an unreadable file
    }

    void KeepPlace()
    {
        Rectangle b = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
        try { File.WriteAllText(placeFile, string.Join(" ", b.X, b.Y, b.Width, b.Height, WindowState, theme)); }
        catch (IOException) { }
    }

    // Everything has its place again after a change of size, zoom or screen. The page hears how much room to leave.
    void Arrange()
    {
        if (WindowState == FormWindowState.Minimized) return;
        float k = Native.Scale(this), zoom = web == null ? 1 : (float)web.ZoomFactor;
        int top = WindowState == FormWindowState.Maximized ? 0 : (int)Math.Round(Grip * k), wide = (int)(3 * 46 * k);
        Rectangle page = new Rectangle(0, top, ClientSize.Width, ClientSize.Height - top);
        splash.Bounds = page;
        if (web != null) web.Bounds = page;
        buttons.Grip = top;
        buttons.Bounds = new Rectangle(ClientSize.Width - wide, 0, wide, (int)Math.Round(Bar * k * zoom));
        if (web == null) return;
        web.CoreWebView2.ExecuteScriptAsync(string.Format(CultureInfo.InvariantCulture,
            "for (const [name, size] of [['--window-buttons', {0}], ['--strip', {1}]]) document.documentElement.style.setProperty(name, size + 'px')",
            wide / k / zoom, top / k / zoom));
    }

    async Task Open()
    {
        splash.Wait("Starting the simulation");
        try
        {
            CoreWebView2Environment.GetAvailableBrowserVersionString();
            if (engine == null)
            {
                engine = new Engine();
                engine.Stopped += delegate(int code) { try { BeginInvoke((Action)delegate { EngineStopped(code); }); } catch (InvalidOperationException) { } };
            }
            Task ready = engine.Running ? Task.FromResult(0) : engine.Start();
            if (web == null) web = await MakePage();
            Arrange();
            await ready;
            ShowPage();
        }
        catch (WebView2RuntimeNotFoundException)
        {
            splash.Problem("Windows needs one more part", "This app draws its screens with WebView2, a free part of Windows that is missing here. "
                + "Get the Evergreen installer from Microsoft, run it, and try again.",
                new Choice("Get it from Microsoft", delegate { Outside("https://developer.microsoft.com/microsoft-edge/webview2"); }),
                new Choice("Try again", async delegate { await Open(); }));
        }
        catch (Exception e) { if (!closing) Problem("The app couldn't start", e.Message); }
    }

    async Task<WebView2> MakePage()
    {
        WebView2 w = new WebView2();
        w.DefaultBackgroundColor = BackColor;
        w.Bounds = splash.Bounds;
        Controls.Add(w);
        w.SendToBack();  // it draws its first picture behind the start screen
        await w.EnsureCoreWebView2Async(await CoreWebView2Environment.CreateAsync(null, Path.Combine(Names.Home, "webview"), null));
        CoreWebView2Settings s = w.CoreWebView2.Settings;
        s.AreDevToolsEnabled = false;
        s.AreBrowserAcceleratorKeysEnabled = false;
        s.IsStatusBarEnabled = false;
        s.IsPasswordAutosaveEnabled = false;
        s.IsGeneralAutofillEnabled = false;
        s.IsNonClientRegionSupportEnabled = true;  // the page's bar moves the window
        w.CoreWebView2.DocumentTitleChanged += delegate { if (!closing) Text = w.CoreWebView2.DocumentTitle; };
        w.CoreWebView2.NewWindowRequested += delegate(object o, CoreWebView2NewWindowRequestedEventArgs e) { e.Handled = true; Outside(e.Uri); };
        w.CoreWebView2.NavigationStarting += delegate(object o, CoreWebView2NavigationStartingEventArgs e)
        {
            if (e.Uri.StartsWith(engine.Address) || e.Uri == "about:blank") return;
            e.Cancel = true;
            Outside(e.Uri);
        };
        w.CoreWebView2.NavigationCompleted += async delegate { await Task.Delay(4000); Reveal(); };  // in case the page never says it is there
        w.CoreWebView2.WebMessageReceived += delegate(object o, CoreWebView2WebMessageReceivedEventArgs e) { Hear(e.WebMessageAsJson); };
        w.CoreWebView2.ContextMenuRequested += OnlyEditing;
        w.CoreWebView2.ProcessFailed += PageFailed;
        w.ZoomFactorChanged += delegate { if (web != null) Arrange(); };
        w.KeyDown += Zoom;
        return w;
    }

    void ShowPage()
    {
        if (closing) return;
        drawn = dim = false;
        SetColors(theme);
        web.CoreWebView2.Navigate(engine.Address);
    }

    void Reveal()
    {
        if (drawn || closing || splash.IsProblem) return;
        drawn = true;
        splash.Hide();
        web.Focus();
        web.CoreWebView2.ExecuteScriptAsync("document.activeElement.blur()");  // the page has the keyboard, but nothing in it is chosen yet
    }

    // The page says which colours it has, and how far training is. The first time, that also means it has been drawn.
    async void Hear(string message)
    {
        Match color = Regex.Match(message, "\"theme\":\"(\\w+)\""), share = Regex.Match(message, "\"training\":(\\d+|null)");
        if (color.Success) { SetColors(color.Groups[1].Value); Arrange(); }
        if (message.Contains("\"dim\":")) { dim = message.Contains("\"dim\":true"); SetColors(theme); }
        if (!share.Success) return;
        int now = share.Groups[1].Value == "null" ? -1 : int.Parse(share.Groups[1].Value);
        if (training >= 0 && now < 0 && ActiveForm != this) Native.Flash(this);
        training = now;
        Native.Progress(this, now);
        if (drawn) return;
        await Task.Delay(120);
        Reveal();
    }

    // A browser's menu offers to save or print the page. Here, only what helps with text.
    static void OnlyEditing(object sender, CoreWebView2ContextMenuRequestedEventArgs e)
    {
        List<string> useful = new List<string>(e.ContextMenuTarget.IsEditable ? new[] { "undo", "redo", "cut", "copy", "paste", "selectAll" }
            : e.ContextMenuTarget.HasSelection ? new[] { "copy" } : new string[0]);
        for (int i = e.MenuItems.Count - 1; i >= 0; i--)
            if (!useful.Contains(e.MenuItems[i].Name)) e.MenuItems.RemoveAt(i);
        e.Handled = e.MenuItems.Count == 0;
    }

    void Zoom(object sender, KeyEventArgs e)
    {
        if (!e.Control) return;
        double z = web.ZoomFactor;
        if (e.KeyCode == Keys.Oemplus || e.KeyCode == Keys.Add) web.ZoomFactor = Math.Min(2, z + 0.1);
        else if (e.KeyCode == Keys.OemMinus || e.KeyCode == Keys.Subtract) web.ZoomFactor = Math.Max(0.6, z - 0.1);
        else if (e.KeyCode == Keys.D0 || e.KeyCode == Keys.NumPad0) web.ZoomFactor = 1;
        else return;
        e.Handled = true;
    }

    void PageFailed(object sender, CoreWebView2ProcessFailedEventArgs e)
    {
        if (closing) return;
        if (e.ProcessFailedKind == CoreWebView2ProcessFailedKind.RenderProcessExited) web.CoreWebView2.Reload();
        else if (e.ProcessFailedKind == CoreWebView2ProcessFailedKind.BrowserProcessExited)
        {
            WebView2 old = web;
            web = null;
            Controls.Remove(old);
            old.Dispose();
            Problem("The screens stopped", "Windows closed the part that draws them. The simulation and any training are still going.");
        }
    }

    // Links to other websites open in your own browser.
    static void Outside(string address)
    {
        Uri uri;
        if (Uri.TryCreate(address, UriKind.Absolute, out uri) && (uri.Scheme == "https" || uri.Scheme == "http"))
            Process.Start(new ProcessStartInfo(uri.AbsoluteUri) { UseShellExecute = true });
    }

    void Problem(string title, string text)
    {
        splash.Problem(title, text,
            new Choice("Try again", async delegate { await Open(); }),
            new Choice("Open the log", delegate { Process.Start(new ProcessStartInfo("notepad.exe", "\"" + logFile + "\"")); }));
    }

    async void EngineStopped(int code)
    {
        if (closing) return;
        training = -1;
        Native.Progress(this, -1);
        if (code == Engine.StartAgain) { splash.Wait("Starting again with the training parts"); await Open(); }
        else Problem("The simulation stopped", "What you saved is safe. Try again, and if this keeps happening, the log says what went wrong.");
    }

    async void OnClosing(object sender, FormClosingEventArgs e)
    {
        if (closed || engine == null) return;
        e.Cancel = true;
        if (closing) return;
        if (training >= 0 && e.CloseReason == CloseReason.UserClosing && MessageBox.Show(this,
            "Training is still going.\n\nClose the app anyway? It saves your robot first, and you can continue later from Train.",
            Names.App, MessageBoxButtons.OKCancel, MessageBoxIcon.Question) != DialogResult.OK) return;
        closing = true;
        KeepPlace();
        if (training >= 0) splash.Wait("Saving your training");
        else Hide();
        await engine.Stop();
        closed = true;
        Close();
    }

    // Only Windows and Put move this window. WinForms also tries it after every maximise, and then adds the height of
    // a title bar that isn't there.
    protected override void SetBoundsCore(int x, int y, int width, int height, BoundsSpecified which)
    {
        if (putting) base.SetBoundsCore(x, y, width, height, which);
    }

    void Put(Rectangle where)
    {
        putting = true;
        Bounds = where;
        putting = false;
    }

    protected override void WndProc(ref Message m)
    {
        const int Size = 0x83, Hit = 0x84, NewScale = 0x2E0;
        if (m.Msg == Size && m.WParam != IntPtr.Zero)
        {
            // Windows takes off its borders and its title bar. Give the height of the title bar back to the page.
            int top = Marshal.ReadInt32(m.LParam, 4);
            base.WndProc(ref m);
            if (Native.IsZoomed(Handle))
            {
                top += Native.Edge(Handle);  // a maximised window sticks out over the screen by its borders
                if (Native.TaskbarHides()) Marshal.WriteInt32(m.LParam, 12, Marshal.ReadInt32(m.LParam, 12) - 2);
            }
            Marshal.WriteInt32(m.LParam, 4, top);
            return;
        }
        if (m.Msg == NewScale)
        {
            int[] r = new int[4];
            Marshal.Copy(m.LParam, r, 0, 4);
            float k = Native.Scale(this);
            MinimumSize = new Size((int)(640 * k), (int)(480 * k));
            Put(Rectangle.FromLTRB(r[0], r[1], r[2], r[3]));
            Arrange();
            return;
        }
        base.WndProc(ref m);
        if (m.Msg != Hit || (int)m.Result != 1 || WindowState == FormWindowState.Maximized) return;
        Point p = PointToClient(Native.Where(m.LParam));  // only the strip on top is not covered by the page
        int corner = 4 * splash.Top;
        m.Result = (IntPtr)(p.X < corner ? 13 : p.X >= ClientSize.Width - corner ? 14 : 12);
    }
}

// Minimise, maximise and close. Windows asks which of them the mouse is on, so its menu for arranging windows
// opens over the middle one, as everywhere else.

sealed class WindowButtons : Control
{
    const int Minimise = 8, Maximise = 9, CloseIt = 20, TopEdge = 12, TopRight = 14;  // Windows' numbers for places in a window
    static readonly int[] Kinds = { Minimise, Maximise, CloseIt };
    static readonly string Symbols = Draw.Has("Segoe Fluent Icons") ? "Segoe Fluent Icons" : "Segoe MDL2 Assets";
    public Look Look = Look.Dark;
    public int Grip;
    int over, down;

    public WindowButtons()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        SetStyle(ControlStyles.Selectable, false);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Form window = FindForm();
        float k = Native.Scale(this);
        int each = Width / 3;
        using (Font font = new Font(Symbols, 10 * k, GraphicsUnit.Pixel))
            for (int i = 0; i < 3; i++)
            {
                int kind = Kinds[i];
                Rectangle r = new Rectangle(i * each, 0, i == 2 ? Width - 2 * each : each, Height);
                bool red = kind == CloseIt && over == kind;
                if (over == kind)
                    using (Brush b = new SolidBrush(red ? Color.FromArgb(down == kind ? 200 : 255, 196, 43, 28) : Color.FromArgb(down == kind ? 14 : 24, Look.Text)))
                        e.Graphics.FillRectangle(b, r);
                string sign = kind == Minimise ? "\uE921" : kind == CloseIt ? "\uE8BB" : window.WindowState == FormWindowState.Maximized ? "\uE923" : "\uE922";
                Color ink = red ? Color.White : Form.ActiveForm == window || over == kind ? Look.Text : Look.Soft;
                e.Graphics.TextRenderingHint = System.Drawing.Text.TextRenderingHint.AntiAliasGridFit;
                using (Brush b = new SolidBrush(ink))
                using (StringFormat middle = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center })
                    e.Graphics.DrawString(sign, font, b, new Rectangle(r.X, Grip / 2, r.Width, Height), middle);
            }
    }

    void Set(int nowOver, int nowDown)
    {
        if (nowOver == over && nowDown == down) return;
        over = nowOver;
        down = nowDown;
        Invalidate();
    }

    protected override void WndProc(ref Message m)
    {
        const int Hit = 0x84, Move = 0xA0, Down = 0xA1, Up = 0xA2, Twice = 0xA3, Leave = 0x2A2;
        int on = m.Msg >= Move && m.Msg <= Twice ? (int)m.WParam : 0;
        if (m.Msg == Hit)
        {
            Point p = PointToClient(Native.Where(m.LParam));
            m.Result = (IntPtr)(p.Y < Grip ? (p.X > Width - 4 * Grip ? TopRight : TopEdge) : Kinds[Math.Max(0, Math.Min(2, p.X * 3 / Width))]);
        }
        else if ((m.Msg == Down || m.Msg == Twice) && (on == TopEdge || on == TopRight)) Native.Send(FindForm().Handle, m.Msg, m.WParam, m.LParam);
        else if (m.Msg == Move) { Set(Array.IndexOf(Kinds, on) < 0 ? 0 : on, on == down ? down : 0); Native.TellWhenLeft(Handle); }
        else if (m.Msg == Leave) Set(0, 0);
        else if (m.Msg == Down || m.Msg == Twice) Set(on, on);
        else if (m.Msg == Up)
        {
            bool pressed = down != 0 && down == on;
            Set(on, 0);
            if (!pressed) return;
            Form window = FindForm();
            bool big = window.WindowState == FormWindowState.Maximized;
            Set(0, 0);
            Native.Post(window.Handle, 0x112, (IntPtr)(on == Minimise ? 0xF020 : on == CloseIt ? 0xF060 : big ? 0xF120 : 0xF030), IntPtr.Zero);
        }
        else base.WndProc(ref m);
    }
}

// What you see while there is no page: the start, the goodbye, and problems.

sealed class Splash : Control
{
    const float Patience = 0.7f;  // seconds before it explains the wait. A quick start shows only the robot
    readonly System.Windows.Forms.Timer tick = new System.Windows.Forms.Timer();
    readonly Stopwatch since = new Stopwatch();
    public Look Look = Look.Dark;
    string title, words = "";

    public Splash()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        tick.Interval = 15;
        tick.Tick += delegate { Invalidate(); };
        VisibleChanged += delegate { if (!Visible) tick.Stop(); };
    }

    public bool IsProblem { get { return title != null; } }

    void Clear()
    {
        foreach (Control c in new System.Collections.ArrayList(Controls)) c.Dispose();
    }

    public void Wait(string what)
    {
        if (title != null || !Visible || !since.IsRunning) since.Restart();
        title = null;
        words = what;
        Clear();
        tick.Start();
        Appear();
    }

    public void Problem(string what, string help, params Choice[] choices)
    {
        title = what;
        words = help;
        Clear();
        tick.Stop();
        foreach (Choice c in choices) Controls.Add(new InkButton(Look, c, Native.Scale(this), Controls.Count == 0));
        Appear();
        Controls[0].Focus();
    }

    void Appear()
    {
        Show();
        Invalidate();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        float k = Native.Scale(this);
        g.SmoothingMode = SmoothingMode.AntiAlias;
        if (title == null)
        {
            float side = 104 * k, x = Width / 2f, y = Height / 2f - 24 * k, t = (float)since.Elapsed.TotalSeconds;
            Draw.Robot(g, new RectangleF(x - side / 2, y - side / 2, side, side), Look.Text);
            if (t < Patience) return;
            Draw.Busy(g, new RectangleF(x - 70 * k, y + 66 * k, 140 * k, 3 * k), Look, -1, t);
            using (Font f = Draw.Font(14 * k, false))
                TextRenderer.DrawText(g, words, f, new Rectangle(0, (int)(y + 84 * k), Width, (int)(24 * k)), Look.Soft, TextFormatFlags.HorizontalCenter);
            return;
        }
        int wide = (int)Math.Min(440 * k, Width - 48 * k), left = (Width - wide) / 2;
        using (Font big = Draw.Font(22 * k, true))
        using (Font small = Draw.Font(14 * k, false))
        {
            const TextFormatFlags Wrap = TextFormatFlags.WordBreak | TextFormatFlags.NoPadding;
            int a = TextRenderer.MeasureText(g, title, big, new Size(wide, 0), Wrap).Height, b = TextRenderer.MeasureText(g, words, small, new Size(wide, 0), Wrap).Height;
            int top = (int)((Height - a - b - 68 * k) / 2);
            TextRenderer.DrawText(g, title, big, new Rectangle(left, top, wide, a), Look.Text, Wrap);
            TextRenderer.DrawText(g, words, small, new Rectangle(left, top + a + (int)(8 * k), wide, b), Look.Soft, Wrap);
            int at = left;
            foreach (Control c in Controls)
            {
                Point place = new Point(at, top + a + b + (int)(32 * k));
                if (c.Location != place) c.Location = place;
                at += c.Width + (int)(8 * k);
            }
        }
    }

    // There is no title bar to hold the window by, so hold it anywhere.
    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left) Native.Drag(FindForm());
    }
}

sealed class Choice
{
    public readonly string Text;
    public readonly Action Do;
    public Choice(string text, Action todo) { Text = text; Do = todo; }
}

// A button like those on the page

sealed class InkButton : Button
{
    readonly Look look;
    readonly bool first;
    readonly float k;
    bool over, down;

    public InkButton(Look look, Choice choice, float k, bool first)
    {
        this.look = look;
        this.k = k;
        this.first = first;
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = look.Back;
        Font = Draw.Font(14 * k, true);
        Text = choice.Text;
        Size = new Size(TextRenderer.MeasureText(Text, Font).Width + (int)(24 * k), (int)(36 * k));
        Click += delegate { choice.Do(); };
        MouseEnter += delegate { over = true; Invalidate(); };
        MouseLeave += delegate { over = down = false; Invalidate(); };
        MouseDown += delegate { down = true; Invalidate(); };
        MouseUp += delegate { down = false; Invalidate(); };
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.Clear(BackColor);
        g.SmoothingMode = SmoothingMode.AntiAlias;
        bool ring = Focused && ShowFocusCues;
        RectangleF all = new RectangleF(1.5f * k, 1.5f * k, Width - 3 * k - 1, Height - 3 * k - 1);
        using (GraphicsPath path = Draw.Round(all, 6 * k))
        {
            using (Brush b = new SolidBrush(first ? Color.FromArgb(down ? 210 : over ? 255 : 240, look.Ink) : over ? look.Edge : look.Raised)) g.FillPath(b, path);
            if (ring) using (Pen p = new Pen(look.Accent, 2 * k)) g.DrawPath(p, path);
        }
        TextRenderer.DrawText(g, Text, Font, ClientRectangle, first ? look.OnInk : look.Text, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
    }
}

// The page's colours, for what is drawn without it. They come from web/src/styles/tokens.css.

sealed class Look
{
    public readonly Color Back, Raised, Edge, Text, Soft, Ink, OnInk, Accent;
    Look(int back, int raised, int edge, int text, int soft, int ink, int onInk, int accent)
    {
        Back = C(back); Raised = C(raised); Edge = C(edge); Text = C(text); Soft = C(soft); Ink = C(ink); OnInk = C(onInk); Accent = C(accent);
    }
    // While the page shows a question, the rest of it lies in the shade: 55% of the colour of dialog::backdrop
    public Look Dimmed()
    {
        return new Look(Shade(Back), Shade(Raised), Shade(Edge), Shade(Text), Shade(Soft), Shade(Ink), Shade(OnInk), Shade(Accent));
    }
    static int Shade(Color c) { return Color.FromArgb((int)(c.R * 0.45 + 8 * 0.55), (int)(c.G * 0.45 + 9 * 0.55), (int)(c.B * 0.45 + 11 * 0.55)).ToArgb(); }
    static Color C(int rgb) { return Color.FromArgb(255, Color.FromArgb(rgb)); }
    public static readonly Look Dark = new Look(0x131518, 0x2a2e34, 0x343940, 0xeceef0, 0xabb1b9, 0xeceef0, 0x17191c, 0x62aaf7);
    public static readonly Look Light = new Look(0xd9dce0, 0xffffff, 0xb9bec5, 0x1a1d21, 0x4f565f, 0x1d2024, 0xf8f9fa, 0x0b5fc9);
    public static Look Named(string theme) { return theme == "light" ? Light : Dark; }
}

static class Draw
{
    public static bool Has(string font) { using (Font f = new Font(font, 10)) return f.Name == font; }

    public static Font Font(float pixels, bool strong)
    {
        string modern = strong ? "Segoe UI Variable Display Semib" : "Segoe UI Variable Text";  // Windows 11
        return new Font(Has(modern) ? modern : strong ? "Segoe UI Semibold" : "Segoe UI", pixels, GraphicsUnit.Pixel);
    }

    public static GraphicsPath Round(RectangleF r, float radius)
    {
        float d = Math.Min(2 * radius, Math.Min(r.Width, r.Height));
        GraphicsPath p = new GraphicsPath();
        p.AddArc(r.X, r.Y, d, d, 180, 90);
        p.AddArc(r.Right - d, r.Y, d, d, 270, 90);
        p.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
        p.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
        p.CloseFigure();
        return p;
    }

    public static Bitmap Picture(string name)
    {
        using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
        using (Bitmap read = new Bitmap(s)) return new Bitmap(read);  // a copy, because the first one needs its stream for as long as it lives
    }

    static Bitmap robot;
    public static void Robot(Graphics g, RectangleF r, Color color)
    {
        if (robot == null) robot = Picture("robot.png");
        ColorMatrix paint = new ColorMatrix(new[] {  // keep only its shape, and give it this colour
            new float[] { 0, 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0, 0 }, new float[] { 0, 0, 0, 1, 0 },
            new float[] { color.R / 255f, color.G / 255f, color.B / 255f, 0, 1 } });
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        using (ImageAttributes a = new ImageAttributes())
        {
            a.SetColorMatrix(paint);
            g.DrawImage(robot, Rectangle.Round(r), 0, 0, robot.Width, robot.Height, GraphicsUnit.Pixel, a);
        }
    }

    // A thin line that fills up, or with share -1 a piece that goes back and forth
    public static void Busy(Graphics g, RectangleF r, Look look, float share, float seconds)
    {
        using (Brush b = new SolidBrush(look.Edge)) using (GraphicsPath p = Round(r, r.Height)) g.FillPath(b, p);
        RectangleF part = r;
        if (share >= 0) part.Width = Math.Max(r.Height, r.Width * share);
        else
        {
            bool still = !SystemInformation.IsMenuAnimationEnabled;
            part.Width = r.Width * 0.35f;
            part.X += (r.Width - part.Width) * (still ? 0.5f : 0.5f - 0.5f * (float)Math.Cos(seconds * 2.6));
        }
        using (Brush b = new SolidBrush(look.Text)) using (GraphicsPath p = Round(part, r.Height)) g.FillPath(b, p);
    }
}

// The Python program that does the work. It listens on this computer only.

sealed class Engine
{
    public const int StartAgain = 3;
    const int UsualPort = 47653;  // always the same if possible, because the page remembers things by address
    readonly int port;
    readonly string running = Path.Combine(Names.Home, "running");
    readonly IntPtr job = Native.KillWithUs();
    readonly object logLock = new object();
    Process process;
    bool up;
    TaskCompletionSource<int> ended;
    public event Action<int> Stopped;

    public Engine() { port = Free(UsualPort) ? UsualPort : AnyPort(); }

    public bool Running { get { return up && !process.HasExited; } }
    public string Address { get { return "http://127.0.0.1:" + port + "/"; } }

    static bool Free(int port)
    {
        TcpListener l = new TcpListener(IPAddress.Loopback, port);
        l.ExclusiveAddressUse = true;
        try { l.Start(); l.Stop(); return true; } catch (SocketException) { return false; }
    }

    static int AnyPort()
    {
        TcpListener l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    // The training parts, but only if they were made for this version of the app
    static string Training()
    {
        string folder = Path.Combine(Names.Home, "training");
        try
        {
            string a = File.ReadAllText(Path.Combine(folder, "training.txt")), b = File.ReadAllText(Path.Combine(Names.Home, "training.txt"));
            return a.Replace("\r", "") == b.Replace("\r", "") ? folder : null;
        }
        catch (IOException) { return null; }
    }

    public async Task Start()
    {
        up = false;
        if (process != null && !process.HasExited) { process.Kill(); process.WaitForExit(5000); }  // the last try hangs
        Directory.CreateDirectory(Names.Work);
        File.WriteAllText(running, "The engine stops when this file is gone.");
        string log = Path.Combine(Names.Home, "log.txt");
        if (File.Exists(log)) File.Copy(log, Path.Combine(Names.Home, "log-before.txt"), true);
        File.WriteAllText(log, DateTime.Now.ToString("s") + " starting\r\n");
        ProcessStartInfo info = new ProcessStartInfo(Path.Combine(Names.Home, "engine", "python.exe"),
            "-m robotlab.cli serve --no-open --port " + port + " --until-gone \"" + running + "\"");
        info.WorkingDirectory = Names.Work;
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        info.RedirectStandardOutput = info.RedirectStandardError = true;
        info.StandardOutputEncoding = info.StandardErrorEncoding = Encoding.UTF8;
        foreach (string name in new[] { "PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV" }) info.EnvironmentVariables.Remove(name);
        info.EnvironmentVariables["PYTHONUTF8"] = "1";
        info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        info.EnvironmentVariables["PYTHONSAFEPATH"] = "1";  // never import a file from your own folder by accident
        info.EnvironmentVariables["ROBOTLAB_APP"] = Names.Home;
        string training = Training();
        if (training != null) info.EnvironmentVariables["PYTHONPATH"] = training;

        ended = new TaskCompletionSource<int>();
        TaskCompletionSource<int> over = ended;
        process = new Process();
        process.StartInfo = info;
        process.EnableRaisingEvents = true;
        process.OutputDataReceived += Log;
        process.ErrorDataReceived += Log;
        Process mine = process;
        process.Exited += delegate { int code = mine.ExitCode; over.TrySetResult(code); if (up && mine == process && Stopped != null) Stopped(code); };
        process.Start();
        Native.AddToJob(job, process);
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        for (int i = 0; i < 1200; i++)  // up to 2 minutes: a virus scanner can make the first start slow
        {
            if (over.Task.IsCompleted) throw new Exception("The simulation closed right after it started. A virus scanner may be holding it back. The log says more.");
            if (await Task.Run((Func<bool>)Answers)) { up = true; return; }
            await Task.Delay(100);
        }
        throw new Exception("The simulation has been starting for two minutes. Your computer may be very busy right now.");
    }

    bool Answers()
    {
        // Asking a port where nobody listens takes Windows 2 seconds, so look first
        if (!Array.Exists(IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners(), delegate(IPEndPoint e) { return e.Port == port; })) return false;
        try
        {
            HttpWebRequest ask = (HttpWebRequest)WebRequest.Create(Address);
            ask.Proxy = null;
            ask.Timeout = 2000;
            using (HttpWebResponse r = (HttpWebResponse)ask.GetResponse()) return r.StatusCode == HttpStatusCode.OK;
        }
        catch (WebException) { return false; }
    }

    void Log(object sender, DataReceivedEventArgs e)
    {
        if (e.Data == null) return;
        lock (logLock)
        {
            try { File.AppendAllText(Path.Combine(Names.Home, "log.txt"), e.Data + "\r\n"); } catch (IOException) { }
        }
    }

    // Ask it to save and stop. The engine itself gives a training run a minute to save.
    public async Task Stop()
    {
        if (process == null || process.HasExited) return;
        try { File.Delete(running); } catch (IOException) { }
        await Task.WhenAny(ended.Task, Task.Delay(75000));
        // Anything still there is ended together with this program, by the job object
    }
}

// Setup

sealed class Payload
{
    const string Mark = "RBLSETUP";
    string file;
    long start;  // of the first cabinet, which is also the length of the app itself
    long[] lengths;

    // A setup file ends with the length of every cabinet, how many there are, and a mark.
    public static Payload Find(string exe)
    {
        using (FileStream f = new FileStream(exe, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            byte[] end = new byte[16];
            f.Seek(-16, SeekOrigin.End);
            f.Read(end, 0, 16);
            if (Encoding.ASCII.GetString(end, 8, 8) != Mark) return null;
            Payload p = new Payload();
            p.file = exe;
            p.lengths = new long[BitConverter.ToInt64(end, 0)];
            byte[] table = new byte[8 * p.lengths.Length];
            f.Seek(-16 - table.Length, SeekOrigin.End);
            f.Read(table, 0, table.Length);
            p.start = f.Length - 16 - table.Length;
            for (int i = 0; i < p.lengths.Length; i++) p.start -= p.lengths[i] = BitConverter.ToInt64(table, 8 * i);
            return p;
        }
    }

    public int Count { get { return lengths.Length; } }
    public void WriteCabinet(int which, string to)
    {
        long from = start;
        for (int i = 0; i < which; i++) from += lengths[i];
        Copy(from, lengths[which], to);
    }
    public void WriteApp(string to) { Copy(0, start, to); }

    void Copy(long from, long count, string to)
    {
        using (FileStream f = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read))
        using (FileStream o = new FileStream(to, FileMode.Create))
        {
            f.Seek(from, SeekOrigin.Begin);
            byte[] part = new byte[1 << 20];
            while (count > 0)
            {
                int n = f.Read(part, 0, (int)Math.Min(part.Length, count));
                if (n <= 0) throw new IOException("This setup file is damaged. Download it again.");
                o.Write(part, 0, n);
                count -= n;
            }
        }
    }
}

static class Setup
{
    public static Mutex Mutex(string home)
    {
        return new Mutex(false, "RobotBrainLab " + home.ToLowerInvariant().Replace('\\', '/'));
    }

    static string Menu { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Names.App + ".lnk"); } }
    static string Desk { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Names.App + ".lnk"); } }

    static int Run(string program, string arguments, string folder)
    {
        ProcessStartInfo info = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, program), arguments);
        info.WorkingDirectory = folder;
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        info.RedirectStandardOutput = true;
        using (Process p = Process.Start(info)) { p.StandardOutput.ReadToEnd(); p.WaitForExit(); return p.ExitCode; }
    }

    // The thousands of small files take a minute or two, so that happens after setup, with the lowest priority.
    static void Small(string folder)
    {
        ProcessStartInfo info = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "compact.exe"), "/c /s:\"" + folder + "\" /a /i /q /exe:lzx *.py");
        info.WorkingDirectory = Environment.SystemDirectory;  // a folder in use can't be removed
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        Process p = Process.Start(info);
        try { p.PriorityClass = ProcessPriorityClass.Idle; } catch (InvalidOperationException) { }
    }

    // Something may still have a file open for a moment: the compression above, or a virus scanner.
    static void Remove(string folder)
    {
        for (int i = 0; Directory.Exists(folder); i++)
        {
            try { Directory.Delete(folder, true); }
            catch (Exception e)
            {
                if (i == 60 || !(e is IOException || e is UnauthorizedAccessException)) throw;
                Thread.Sleep(500);
            }
        }
    }

    static void CheckClosed(string home)
    {
        using (Mutex only = Mutex(home))
        {
            try { if (!only.WaitOne(3000)) throw new Exception(Names.App + " is open. Close it first, then try again."); }
            catch (AbandonedMutexException) { }
            only.ReleaseMutex();
        }
    }

    public static void Install(Payload payload, string home, bool shortcuts, Action<string, float> say)
    {
        CheckClosed(home);
        Directory.CreateDirectory(home);
        DriveInfo drive = new DriveInfo(Path.GetPathRoot(home));
        if (drive.AvailableFreeSpace < 1500L << 20) throw new Exception("Setup needs 1.5 GB of free space for a moment. Free some up, then try again.");
        float all = payload.Count + 2;
        string old = Path.Combine(home, "engine"), cab = Path.Combine(home, "app.cab");
        Remove(old);
        for (int i = 0; i < payload.Count; i++)
        {
            say("Unpacking", i / all);
            payload.WriteCabinet(i, cab);
            if (Run("expand.exe", "app.cab -F:* .", home) != 0) throw new Exception("The files couldn't be unpacked. Is the disk full?");
        }
        File.Delete(cab);
        foreach (string line in File.ReadAllLines(Path.Combine(home, "files.txt")))
        {
            int space = line.IndexOf(' ');
            FileInfo file = new FileInfo(Path.Combine(home, line.Substring(space + 1)));
            if (!file.Exists || file.Length != long.Parse(line.Substring(0, space)))
                throw new Exception("A file didn't unpack properly: " + file.Name + ". Download the setup again.");
        }
        payload.WriteApp(Path.Combine(home, Names.Exe));
        say("Making it smaller", (all - 2) / all);
        // Windows stores these files compressed, and they open as usual. Fine if this disk can't do it.
        Run("compact.exe", "/c /s /a /i /q /exe:lzx *.dll *.pyd *.exe *.stl *.obj *.pt", old);
        // Loading everything once lets the virus scanner look at it now, instead of when the app first opens
        say("Getting ready", (all - 1) / all);
        Run(Path.Combine(old, "python.exe"), "-I -c \"import robotlab.server, robotlab.play\"", home);
        Small(old);
        if (!shortcuts) return;
        string exe = Path.Combine(home, Names.Exe);
        Shortcut(Menu, exe);
        Shortcut(Desk, exe);
        using (RegistryKey key = Registry.CurrentUser.CreateSubKey(Names.Key))
        {
            key.SetValue("DisplayName", Names.App);
            key.SetValue("DisplayVersion", Assembly.GetExecutingAssembly().GetName().Version.ToString(3));
            key.SetValue("DisplayIcon", exe);
            key.SetValue("InstallLocation", home);
            key.SetValue("UninstallString", "\"" + exe + "\" --uninstall");
            key.SetValue("NoModify", 1);
            key.SetValue("NoRepair", 1);
        }
    }

    static void Shortcut(string file, string exe)
    {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link = shell.CreateShortcut(file);
        link.TargetPath = exe;
        link.WorkingDirectory = Path.GetDirectoryName(exe);
        link.Description = "Design, train and test robot brains";
        link.Save();
    }

    // A program can't delete itself, so a copy in the temporary folder does the work.
    public static int Uninstall(string home, bool quiet)
    {
        if (home == null)
        {
            if (!quiet && MessageBox.Show("Remove " + Names.App + " and its training parts?\n\nYour brains, worlds and training runs stay in\n" + Names.Work,
                Names.App, MessageBoxButtons.OKCancel, MessageBoxIcon.Question) != DialogResult.OK) return 0;
            CheckClosed(Names.Home);
            string copy = Path.Combine(Path.GetTempPath(), "RobotBrainLab-uninstall.exe");
            File.Copy(Application.ExecutablePath, copy, true);
            Process.Start(new ProcessStartInfo(copy, "--uninstall --dir \"" + Names.Home + "\"" + (quiet ? " --quiet" : "")) { UseShellExecute = false });
            return 0;
        }
        if (!File.Exists(Path.Combine(home, "engine", "python.exe"))) throw new Exception(Names.App + " isn't in " + home);
        for (int i = 0; ; i++)  // the program that started us may need a moment to end
        {
            try { File.Delete(Path.Combine(home, Names.Exe)); break; }
            catch (UnauthorizedAccessException) { if (i == 40) throw; Thread.Sleep(250); }
        }
        foreach (string name in Names.Folders) Remove(Path.Combine(home, name));
        foreach (string name in Names.Files) File.Delete(Path.Combine(home, name));
        if (Directory.GetFileSystemEntries(home).Length == 0) Directory.Delete(home);
        using (RegistryKey key = Registry.CurrentUser.OpenSubKey(Names.Key))
        {
            if (key != null && string.Equals((string)key.GetValue("InstallLocation"), home, StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(Menu);
                File.Delete(Desk);
                Registry.CurrentUser.DeleteSubKeyTree(Names.Key);
            }
        }
        if (!quiet) MessageBox.Show(Names.App + " is gone. Your own work is still in\n" + Names.Work, Names.App);
        return 0;
    }
}

sealed class SetupWindow : Form
{
    readonly Look look = Look.Dark;
    readonly float k;
    readonly Bitmap scene = Draw.Picture("scene.jpg");
    readonly System.Windows.Forms.Timer tick = new System.Windows.Forms.Timer();
    string title = Names.App, words, more = "";
    float share = -1;
    bool busy, done;

    public SetupWindow(Payload payload, string home, bool shortcuts)
    {
        k = Native.Scale(this);
        Text = "Set up " + Names.App;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleMode = AutoScaleMode.None;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        DoubleBuffered = true;
        BackColor = look.Back;
        ClientSize = new Size((int)(760 * k), (int)(400 * k));
        Native.Frame(this, look);
        bool there = File.Exists(Path.Combine(home, Names.Exe));
        words = there ? "This puts the new version in place of the old one. Your brains, worlds and training runs stay as they are."
            : "Design, train and test brains for robots that walk, drive and fly. Everything runs on this computer.";
        more = "About 200 MB. Training a robot to walk also needs an NVIDIA graphics card and a 2.4 GB download later. The rest works without them.";
        InkButton go = null;
        go = new InkButton(look, new Choice(there ? "Update" : "Install", async delegate
        {
            if (done)
            {
                Process.Start(new ProcessStartInfo(Path.Combine(home, Names.Exe)) { UseShellExecute = false });
                Close();
                return;
            }
            busy = true;
            go.Visible = false;
            tick.Start();
            more = "";
            string label;
            try
            {
                await Task.Run(delegate { Setup.Install(payload, home, shortcuts, delegate(string what, float now) { BeginInvoke((Action)delegate { words = what; share = now; }); }); });
                done = true;
                label = "Open";
                title = "Ready to use";
                words = "You'll find it in the Start menu and on your desktop. You can delete the setup file.";
            }
            catch (Exception e)
            {
                label = "Try again";
                title = "That didn't work";
                words = e.Message;
            }
            busy = false;
            tick.Stop();
            go.Text = label;
            go.Visible = true;
            go.Focus();
            Invalidate();
        }), k, true);
        go.Location = new Point((int)(30 * k), (int)(332 * k));
        Controls.Add(go);
        AcceptButton = go;
        tick.Interval = 30;
        tick.Tick += delegate { Invalidate(new Rectangle(0, 0, (int)(330 * k), ClientSize.Height)); };
        FormClosing += delegate(object o, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        RectangleF right = new RectangleF(340 * k, 0, 412 * k, 392 * k);
        if (scene != null)
            using (TextureBrush b = new TextureBrush(scene))
            using (GraphicsPath p = Draw.Round(right, 10 * k))
            {
                b.TranslateTransform(right.X, right.Y);
                b.ScaleTransform(right.Width / scene.Width, right.Height / scene.Height);
                g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                g.FillPath(b, p);
            }
        Draw.Robot(g, new RectangleF(20 * k, 20 * k, 64 * k, 64 * k), look.Text);
        const TextFormatFlags Wrap = TextFormatFlags.WordBreak | TextFormatFlags.NoPadding;
        int left = (int)(32 * k), wide = (int)(276 * k), y = (int)(98 * k);
        using (Font big = Draw.Font(26 * k, true))
        using (Font normal = Draw.Font(14 * k, false))
        using (Font small = Draw.Font(12.5f * k, false))
        {
            TextRenderer.DrawText(g, title, big, new Rectangle(left, y, wide, (int)(40 * k)), look.Text, Wrap);
            y += (int)(44 * k);
            int tall = TextRenderer.MeasureText(g, words, normal, new Size(wide, 0), Wrap).Height;
            TextRenderer.DrawText(g, words, normal, new Rectangle(left, y, wide, tall), look.Text, Wrap);
            y += tall + (int)(14 * k);
            TextRenderer.DrawText(g, more, small, new Rectangle(left, y, wide, (int)(100 * k)), look.Soft, Wrap);
        }
        if (busy) Draw.Busy(g, new RectangleF(left, 350 * k, wide, 4 * k), look, share, 0);
    }
}

static class Native
{
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window, int what, ref int value, int size);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window, int how);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr window);
    [DllImport("user32.dll")] public static extern bool IsZoomed(IntPtr window);
    [DllImport("user32.dll")] static extern uint GetDpiForWindow(IntPtr window);
    [DllImport("user32.dll")] static extern int GetSystemMetricsForDpi(int what, uint dpi);
    [DllImport("user32.dll")] static extern bool ReleaseCapture();
    [DllImport("user32.dll", EntryPoint = "SendMessageW")] public static extern IntPtr Send(IntPtr window, int message, IntPtr w, IntPtr l);
    [DllImport("user32.dll", EntryPoint = "PostMessageW")] public static extern bool Post(IntPtr window, int message, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] static extern bool TrackMouseEvent(ref Track track);
    [DllImport("user32.dll")] static extern bool FlashWindowEx(ref Flashing how);
    [DllImport("shell32.dll")] static extern IntPtr SHAppBarMessage(int message, ref Taskbar about);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr security, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int what, IntPtr info, int size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

    [StructLayout(LayoutKind.Sequential)]
    struct Limits
    {
        public long ProcessTime, JobTime;
        public uint Flags;
        public UIntPtr MinimumSet, MaximumSet;
        public uint ActiveProcesses;
        public UIntPtr Affinity;
        public uint Priority, Scheduling;
        public ulong Io1, Io2, Io3, Io4, Io5, Io6;
        public UIntPtr ProcessMemory, JobMemory, PeakProcess, PeakJob;
    }

    [StructLayout(LayoutKind.Sequential)] struct Track { public int Size, Flags; public IntPtr Window; public int Time; }
    [StructLayout(LayoutKind.Sequential)] struct Flashing { public int Size; public IntPtr Window; public int Flags, Count, Time; }
    [StructLayout(LayoutKind.Sequential)] struct Taskbar { public int Size; public IntPtr Window; public int Message, Edge, L, T, R, B; public IntPtr More; }

    [ComImport, Guid("ea1afb91-9e28-4b86-90e9-9e9f8a5eefaf"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface ITaskbarList3
    {
        void HrInit();
        void AddTab(IntPtr window);
        void DeleteTab(IntPtr window);
        void ActivateTab(IntPtr window);
        void SetActiveAlt(IntPtr window);
        void MarkFullscreenWindow(IntPtr window, bool full);
        void SetProgressValue(IntPtr window, ulong done, ulong total);
        void SetProgressState(IntPtr window, int state);
    }
    static ITaskbarList3 taskbar;

    // On the app's button in the taskbar. -1 takes it away.
    public static void Progress(Form form, int percent)
    {
        try
        {
            if (taskbar == null)
            {
                if (percent < 0) return;
                taskbar = (ITaskbarList3)Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("56fdf344-fd6d-11d0-958a-006097c9a090")));
                taskbar.HrInit();
            }
            taskbar.SetProgressState(form.Handle, percent < 0 ? 0 : percent == 0 ? 1 : 2);
            if (percent > 0) taskbar.SetProgressValue(form.Handle, (ulong)percent, 100);
        }
        catch (COMException) { }  // no taskbar right now
    }

    public static void Flash(Form form)
    {
        Flashing f = new Flashing { Window = form.Handle, Flags = 2 | 12, Count = 3 };
        f.Size = Marshal.SizeOf(f);
        FlashWindowEx(ref f);
    }

    public static float Scale(Control c)
    {
        uint dpi = GetDpiForWindow(c.Handle);
        return dpi == 0 ? 1 : dpi / 96f;
    }

    // How thick the border is that you resize a window by
    public static int Edge(IntPtr window)
    {
        uint dpi = GetDpiForWindow(window);
        return GetSystemMetricsForDpi(33, dpi) + GetSystemMetricsForDpi(92, dpi);
    }

    public static bool TaskbarHides()
    {
        Taskbar t = new Taskbar();
        t.Size = Marshal.SizeOf(t);
        return ((int)SHAppBarMessage(4, ref t) & 1) != 0;
    }

    public static Point Where(IntPtr l) { long v = l.ToInt64(); return new Point((short)(v & 0xffff), (short)((v >> 16) & 0xffff)); }

    public static void Drag(Form form)
    {
        ReleaseCapture();
        Send(form.Handle, 0xA1, (IntPtr)2, IntPtr.Zero);
    }

    public static void TellWhenLeft(IntPtr window)
    {
        Track t = new Track { Flags = 0x12, Window = window };
        t.Size = Marshal.SizeOf(t);
        TrackMouseEvent(ref t);
    }

    // The colours of what Windows draws around a window. Windows 10 ignores all but the first.
    public static void Frame(Form form, Look look)
    {
        int dark = look == Look.Dark ? 1 : 0, back = ColorTranslator.ToWin32(look.Back), text = ColorTranslator.ToWin32(look.Text), edge = ColorTranslator.ToWin32(look.Edge);
        DwmSetWindowAttribute(form.Handle, 20, ref dark, 4);
        DwmSetWindowAttribute(form.Handle, 34, ref edge, 4);
        DwmSetWindowAttribute(form.Handle, 35, ref back, 4);
        DwmSetWindowAttribute(form.Handle, 36, ref text, 4);
    }

    // Everything the engine starts ends when this program ends, even if it crashes.
    public static IntPtr KillWithUs()
    {
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        Limits limits = new Limits();
        limits.Flags = 0x2000;
        int size = Marshal.SizeOf(limits);
        IntPtr p = Marshal.AllocHGlobal(size);
        Marshal.StructureToPtr(limits, p, false);
        SetInformationJobObject(job, 9, p, size);
        Marshal.FreeHGlobal(p);
        return job;
    }

    public static void AddToJob(IntPtr job, Process process) { AssignProcessToJobObject(job, process.Handle); }

    // Bring the window that is already open to the front. False if there is none to see.
    public static bool ShowOther(string home)
    {
        int me = Process.GetCurrentProcess().Id;
        foreach (Process p in Process.GetProcessesByName(Path.GetFileNameWithoutExtension(Names.Exe)))
        {
            try
            {
                if (p.Id == me || p.MainWindowHandle == IntPtr.Zero) continue;
                if (!string.Equals(Path.GetDirectoryName(p.MainModule.FileName), home, StringComparison.OrdinalIgnoreCase)) continue;
                if (IsIconic(p.MainWindowHandle)) ShowWindow(p.MainWindowHandle, 9);
                SetForegroundWindow(p.MainWindowHandle);
                return true;
            }
            catch (Exception) { }  // it just ended, or belongs to someone else
        }
        return false;
    }
}
