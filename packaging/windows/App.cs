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
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Robot Brain Lab")]
[assembly: AssemblyProduct("Robot Brain Lab")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]

static class Names
{
    public const string App = "Robot Brain Lab";
    public const string Exe = "Robot Brain Lab.exe";
    public const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\RobotBrainLab";
    public static readonly Color Dark = Color.FromArgb(13, 39, 34), Cream = Color.FromArgb(250, 240, 215), Yellow = Color.FromArgb(247, 183, 51);

    // What setup and the app put in the app's folder. Nothing else is ever deleted from it.
    public static readonly string[] Folders = { "engine", "training", "training.new", "tmp", "webview" };
    public static readonly string[] Files = {
        "Microsoft.Web.WebView2.Core.dll", "Microsoft.Web.WebView2.WinForms.dll", "WebView2Loader.dll",
        "training.txt", "files.txt", "LICENSES.txt", "log.txt", "window.txt", "running", "app.cab", Exe };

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

// The app's window

sealed class AppWindow : Form
{
    readonly Label words = new Label();
    WebView2 web;
    Engine engine;
    bool closing, closed;

    public AppWindow()
    {
        Text = Names.App;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor = Names.Dark;
        AutoScaleMode = AutoScaleMode.None;
        MinimumSize = new Size(420, 500);
        words.Dock = DockStyle.Fill;
        words.TextAlign = ContentAlignment.MiddleCenter;
        words.ForeColor = Names.Cream;
        words.Font = new Font("Segoe UI", 14);
        words.Text = "Waking the robots";
        Controls.Add(words);
        Place();
        Native.DarkTitle(this);
        Shown += async delegate { await Open(); };
        FormClosing += OnClosing;
    }

    string PlaceFile { get { return Path.Combine(Names.Home, "window.txt"); } }

    void Place()
    {
        Rectangle screen = Screen.PrimaryScreen.WorkingArea;
        Size = new Size(Math.Min(screen.Width, screen.Width * 3 / 4), screen.Height * 7 / 8);
        StartPosition = FormStartPosition.CenterScreen;
        try
        {
            string[] n = File.ReadAllText(PlaceFile).Split(' ');
            Rectangle last = new Rectangle(int.Parse(n[0]), int.Parse(n[1]), int.Parse(n[2]), int.Parse(n[3]));
            foreach (Screen s in Screen.AllScreens)
                if (Rectangle.Intersect(s.WorkingArea, last).Height > 200 && Rectangle.Intersect(s.WorkingArea, last).Width > 200)
                {
                    StartPosition = FormStartPosition.Manual;
                    Bounds = last;
                }
            if (n[4] == "Maximized") WindowState = FormWindowState.Maximized;
        }
        catch (Exception) { }  // first start, or an unreadable file
    }

    void KeepPlace()
    {
        Rectangle b = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
        try { File.WriteAllText(PlaceFile, b.X + " " + b.Y + " " + b.Width + " " + b.Height + " " + WindowState); }
        catch (IOException) { }
    }

    async Task Open()
    {
        try
        {
            try { CoreWebView2Environment.GetAvailableBrowserVersionString(); }
            catch (WebView2RuntimeNotFoundException)
            {
                throw new Exception("Windows' WebView2 is missing. Get the free Evergreen installer from Microsoft at\n"
                    + "https://developer.microsoft.com/microsoft-edge/webview2 and open this app again.");
            }
            engine = new Engine();
            engine.Stopped += delegate(int code) { try { BeginInvoke((Action)delegate { EngineStopped(code); }); } catch (InvalidOperationException) { } };
            Task ready = engine.Start();
            web = new WebView2();
            web.Dock = DockStyle.Fill;
            web.DefaultBackgroundColor = Names.Dark;
            web.Visible = false;
            Controls.Add(web);
            CoreWebView2Environment env = await CoreWebView2Environment.CreateAsync(null, Path.Combine(Names.Home, "webview"), null);
            await web.EnsureCoreWebView2Async(env);
            CoreWebView2Settings s = web.CoreWebView2.Settings;
            s.AreDefaultContextMenusEnabled = true;
            s.AreDevToolsEnabled = false;
            s.AreBrowserAcceleratorKeysEnabled = false;
            s.IsStatusBarEnabled = false;
            s.IsZoomControlEnabled = true;
            s.IsPasswordAutosaveEnabled = false;
            s.IsGeneralAutofillEnabled = false;
            web.CoreWebView2.DocumentTitleChanged += delegate { if (!closing) Text = web.CoreWebView2.DocumentTitle; };
            web.CoreWebView2.NewWindowRequested += delegate(object o, CoreWebView2NewWindowRequestedEventArgs e) { e.Handled = true; Outside(e.Uri); };
            web.CoreWebView2.NavigationStarting += delegate(object o, CoreWebView2NavigationStartingEventArgs e)
            {
                if (e.Uri.StartsWith(engine.Address) || e.Uri == "about:blank") return;
                e.Cancel = true;
                Outside(e.Uri);
            };
            await ready;
            ShowPage();
        }
        catch (Exception e) { if (!closing) Problem(e.Message); }
    }

    void ShowPage()
    {
        if (closing) return;
        web.CoreWebView2.Navigate(engine.Address);
        web.Visible = true;
        web.BringToFront();
        web.Focus();
    }

    // Links to other websites open in your own browser.
    static void Outside(string address)
    {
        Uri uri;
        if (Uri.TryCreate(address, UriKind.Absolute, out uri) && (uri.Scheme == "https" || uri.Scheme == "http"))
            Process.Start(new ProcessStartInfo(uri.AbsoluteUri) { UseShellExecute = true });
    }

    void Problem(string text)
    {
        if (web != null) web.Visible = false;
        words.Text = text + "\n\nDetails are in " + Path.Combine(Names.Home, "log.txt");
        words.BringToFront();
    }

    async void EngineStopped(int code)
    {
        if (closing) return;
        if (code != Engine.StartAgain) { Problem("The engine stopped. Close this window and open the app again."); return; }
        web.Visible = false;
        words.Text = "Starting again with the training parts";
        try { await engine.Start(); ShowPage(); }
        catch (Exception e) { Problem(e.Message); }
    }

    async void OnClosing(object sender, FormClosingEventArgs e)
    {
        if (closed || engine == null) return;
        e.Cancel = true;
        if (closing) return;
        bool training = Text.StartsWith("Training");
        if (training && e.CloseReason == CloseReason.UserClosing && MessageBox.Show(this,
            "Training is still going.\n\nClose the app anyway? It saves your robot first, and you can continue later from Train.",
            Names.App, MessageBoxButtons.OKCancel, MessageBoxIcon.Question) != DialogResult.OK) return;
        closing = true;
        KeepPlace();
        if (training)
        {
            words.Text = "Saving your training";
            if (web != null) web.Visible = false;
        }
        else Hide();
        await engine.Stop();
        closed = true;
        Close();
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
    TaskCompletionSource<int> ended;
    public event Action<int> Stopped;

    public Engine() { port = Free(UsualPort) ? UsualPort : AnyPort(); }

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
        Directory.CreateDirectory(Names.Work);
        File.WriteAllText(running, "The engine stops when this file is gone.");
        File.WriteAllText(Path.Combine(Names.Home, "log.txt"), DateTime.Now.ToString("s") + " starting\r\n");
        ProcessStartInfo info = new ProcessStartInfo(Path.Combine(Names.Home, "engine", "python.exe"),
            "-m robotlab.cli serve --no-open --port " + port + " --until-gone \"" + running + "\"");
        info.WorkingDirectory = Names.Work;
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        info.RedirectStandardOutput = info.RedirectStandardError = true;
        info.StandardOutputEncoding = info.StandardErrorEncoding = Encoding.UTF8;
        foreach (string name in new[] { "PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV" }) info.EnvironmentVariables.Remove(name);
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
        bool ready = false;
        process.Exited += delegate { int code = mine.ExitCode; over.TrySetResult(code); if (ready && Stopped != null) Stopped(code); };
        process.Start();
        Native.AddToJob(job, process);
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        for (int i = 0; i < 480; i++)  // up to 2 minutes: a virus scanner can make the first start slow
        {
            if (over.Task.IsCompleted) throw new Exception("The engine didn't start.");
            if (await Task.Run((Func<bool>)Answers)) { ready = true; return; }
            await Task.Delay(250);
        }
        throw new Exception("The engine takes too long to start.");
    }

    bool Answers()
    {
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

    public static void Install(Payload payload, string home, bool shortcuts, Action<string> say)
    {
        CheckClosed(home);
        Directory.CreateDirectory(home);
        DriveInfo drive = new DriveInfo(Path.GetPathRoot(home));
        if (drive.AvailableFreeSpace < 1500L << 20) throw new Exception("Setup needs 1.5 GB of free space for a moment. Free some up, then try again.");
        say("Unpacking");
        string old = Path.Combine(home, "engine"), cab = Path.Combine(home, "app.cab");
        Remove(old);
        for (int i = 0; i < payload.Count; i++)
        {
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
        say("Making it smaller");
        // Windows stores these files compressed, and they open as usual. Fine if this disk can't do it.
        Run("compact.exe", "/c /s /a /i /q /exe:lzx *.dll *.pyd *.exe *.stl *.obj *.pt", old);
        // Loading everything once lets the virus scanner look at it now, instead of when the app first opens
        say("Getting ready");
        Run(Path.Combine(old, "python.exe"), "-I -c \"import robotlab.server, robotlab.play\"", home);
        Small(old);
        if (!shortcuts) return;
        say("Adding it to the Start menu");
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
    readonly Label title = new Label(), words = new Label();
    readonly Button go = new Button();
    readonly ProgressBar bar = new ProgressBar();
    bool busy, done;

    public SetupWindow(Payload payload, string home, bool shortcuts)
    {
        float k;
        using (Graphics g = CreateGraphics()) k = g.DpiX / 96f;
        Text = Names.App + " setup";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleMode = AutoScaleMode.None;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Names.Dark;
        ForeColor = Names.Cream;
        ClientSize = new Size((int)(460 * k), (int)(250 * k));
        title.SetBounds((int)(28 * k), (int)(24 * k), (int)(404 * k), (int)(40 * k));
        title.Font = new Font("Segoe UI Semibold", 18);
        title.Text = Names.App;
        words.SetBounds((int)(30 * k), (int)(72 * k), (int)(400 * k), (int)(90 * k));
        words.Font = new Font("Segoe UI", 10);
        words.Text = "Build, train and test robot brains on your own computer.\n\nIt takes about 200 MB. Training needs an NVIDIA graphics card "
            + "and a bigger download, which the app offers when you want it.";
        bar.SetBounds((int)(30 * k), (int)(196 * k), (int)(400 * k), (int)(10 * k));
        bar.Style = ProgressBarStyle.Marquee;
        bar.Visible = false;
        go.SetBounds((int)(30 * k), (int)(184 * k), (int)(130 * k), (int)(38 * k));
        go.Font = new Font("Segoe UI Semibold", 11);
        go.Text = "Install";
        go.FlatStyle = FlatStyle.Flat;
        go.FlatAppearance.BorderSize = 0;
        go.BackColor = Names.Yellow;
        go.ForeColor = Names.Dark;
        Controls.AddRange(new Control[] { title, words, bar, go });
        AcceptButton = go;
        Native.DarkTitle(this);
        FormClosing += delegate(object o, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
        go.Click += async delegate
        {
            if (done)
            {
                Process.Start(new ProcessStartInfo(Path.Combine(home, Names.Exe)) { UseShellExecute = false });
                Close();
                return;
            }
            busy = true;
            go.Visible = false;
            bar.Visible = true;
            try
            {
                await Task.Run(delegate { Setup.Install(payload, home, shortcuts, delegate(string s) { BeginInvoke((Action)delegate { words.Text = s; }); }); });
                done = true;
                go.Text = "Open";
                words.Text = "It's ready. You'll find it in the Start menu and on your desktop. You can delete the setup file.";
            }
            catch (Exception e)
            {
                go.Text = "Try again";
                words.Text = e.Message;
            }
            busy = false;
            bar.Visible = false;
            go.Visible = true;
        };
    }
}

static class Native
{
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window, int what, ref int value, int size);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window, int how);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr window);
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

    public static void DarkTitle(Form form)
    {
        EventHandler paint = delegate
        {
            int yes = 1, color = ColorTranslator.ToWin32(Names.Dark);
            DwmSetWindowAttribute(form.Handle, 20, ref yes, 4);
            DwmSetWindowAttribute(form.Handle, 35, ref color, 4);  // Windows 11 only. Others ignore it
        };
        form.HandleCreated += paint;
        if (form.IsHandleCreated) paint(form, EventArgs.Empty);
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
