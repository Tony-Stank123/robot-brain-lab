# Selling or sharing the app

Written on 2026-12-23. The store and signing facts were read on Microsoft's own pages that week, and they change, so check them again before you
pay for anything. This isn't legal advice.

## Where it stands

The app works on the PC it was made on. Nobody else has used it yet. That is why it is version 0.10.0 and not 1.0.

| Ready | Not ready |
|---|---|
| One setup file, own window, uninstaller | Not signed, so Windows warns people who download it |
| Ten lessons, an example training run, project export | Not tried on another PC, on Windows 10, or without an NVIDIA card |
| Licence texts of everything inside (Settings, **Licences**) | No setup file to download yet |
| No account, and nothing is sent anywhere | No address where buyers can get help |

## Do these in order

1. **Give it to three people first.** [FRIEND_TEST.md](FRIEND_TEST.md) says how. Try to include a PC without an NVIDIA card and one with Windows 10.
   It costs nothing, and it finds the problems that would otherwise become refunds and bad reviews.
2. **Check the name.** No product called exactly "Robot Brain Lab" turned up, but a company named [RobotLAB](https://www.robotlab.com/)
   sells robots and lessons to schools, which is close. Search the trademark register of your country before you spend anything on the name.
3. **The licence is chosen:** MIT, since 2026-12-25. Anyone may use, change and sell the code. You can still sell the app, lessons or help, but so can others.
4. **Choose where to offer it.** See below.
5. **Set up an address for questions**, and put it in the listing.

## Where to offer it

| Way | Cost | Windows warning | Good to know |
|---|---|---|---|
| **Microsoft Store, MSIX package** (my advice) | Free for individuals | None | Microsoft signs it, hosts it and updates it. It takes 15% of sales through its own payment system, and nothing from an app (not a game) that uses another one |
| Microsoft Store, the setup file we have | A certificate | Few | It must be signed, and you host the file yourself |
| Your own page, signed | About $10 a month, or $150 to $300 a year | At first, until enough people have installed it | The cheap Azure option takes individuals only in the USA and Canada |
| Your own page, not signed | Free | Strong, and many people will stop there | Fine for friends |
| Open source, signed by the SignPath Foundation | Free if they accept the project | At first | Everyone can read and copy the code |

To register for the Store, start at [storedeveloper.microsoft.com](https://storedeveloper.microsoft.com). It asks for a government ID and a photo of
your face, and you can't change the country later. Only you can do that.

An MSIX package still has to be made. A Store app can't write into its own folder, and today the log and the training parts live there, so
they have to move first.

## Is it worth money?

Nobody can promise that, and it hasn't been tested. What can be said:

- **For:** you see a robot walk within a minute, with no Python, no Linux and no commands. You can see the code behind everything and take it along.
- **Against:** the tools professionals use (MuJoCo, mjlab, Isaac Lab, ROS 2) are free. People who can already use them don't need this.
- So the people who might pay are beginners, teachers and clubs, for the easy start and the lessons.

A cautious way to find out: give the app away, ask the first users what they would miss, and charge later for something specific, such as
a set of lessons for a class. Asking for money before ten strangers have finished lesson 3 would tell you little.

## Licences of what is inside

Every part that is shipped or downloaded allows selling, as long as its licence text comes along. The app does that: **Settings**, **Licences**, and
`LICENSES.txt` in its folder. One package that training would have pulled in (`torchrunx`, GPL) is left out. Only training on several graphics cards uses it.

- The Go1 model is under BSD-3-Clause, so you may ship it. "Unitree" and "Go1" are still another company's names. Say "includes a model of the Unitree Go1", and don't make it
  look as if they were involved.
- After adding a package, check its licence again.

## Text for a store page

> **Robot Brain Lab**
>
> Build a brain for a robot, train it, and find out what knocks it down.
>
> A robot dog walks on your screen within a minute. Steer it, push it, put stairs in its way. Ten short lessons take you from steering to
> building and training brains of your own, and give you the words engineers use.
>
> - Connect nodes to make a brain, or write it in Python
> - Let it practise, and watch it get better
> - Build worlds with ramps, stairs, walls and ice
> - Test it: shoves, slippery floors, broken legs
> - See the code behind every brain, and export it as a project for GitHub
> - Three machines: a robot dog, a drone and a rover. Or bring in your own as a URDF or MuJoCo file
> - Place a flag, and train a machine to reach it past obstacles
>
> Everything runs on your PC. No account, and nothing is sent anywhere.
>
> Teaching a robot to walk from nothing needs an NVIDIA graphics card and a 2.4 GB download. Everything else works without them.
> The robots are simulated. Brains made here haven't been tried on real robots.

Keep the last two paragraphs. They cost a few sales and prevent refunds.

The pictures are in [pictures](pictures). They show the real app, 1600 by 1000 pixels.

**Privacy text**, which the Store asks for on a page with its own address: "Robot Brain Lab runs on your computer. It doesn't collect, store or send any personal
information. It uses the internet only when you ask it to download the training parts, which come from pypi.org and pytorch.org. Its window is drawn by Microsoft Edge WebView2, which is part of Windows and follows your Windows
privacy settings."

## Sources

[Signing options](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/code-signing-options),
[Store FAQ](https://learn.microsoft.com/en-us/windows/apps/publish/faq/get-started-with-the-microsoft-store),
[free registration](https://blogs.windows.com/windowsdeveloper/2025/09/10/free-developer-registration-for-individual-developers-on-microsoft-store/),
[rules for setup files in the Store](https://learn.microsoft.com/en-us/windows/apps/publish/publish-your-app/msi/app-package-requirements),
[Azure signing prices](https://azure.microsoft.com/en-us/pricing/details/artifact-signing/)
