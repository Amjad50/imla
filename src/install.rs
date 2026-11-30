//! Self-installing systemd user service and desktop file.
//!
//! imla ships as one binary; `imla install` writes the systemd user unit and
//! XDG desktop entry pointing at that exact binary path, reloads systemd, and
//! enables + starts the service so dictation auto-starts with the session.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

const ICON_SVG: &str = include_str!("../assets/imla.svg");

fn systemd_unit_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".config"))
        .join("systemd/user/imla.service")
}

fn desktop_file_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".local/share"))
        .join(format!("applications/{}.desktop", crate::APP_ID))
}

fn icon_file_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".local/share"))
        .join(format!("icons/hicolor/scalable/apps/{}.svg", crate::APP_ID))
}

fn render_service(exe: &Path) -> String {
    let exe = exe.display();
    format!(
        "[Unit]\n\
         Description=imla voice dictation\n\
         Documentation=https://github.com/Amjad50/imla\n\
         PartOf=graphical-session.target\n\
         After=graphical-session.target\n\
         \n\
         [Service]\n\
         ExecStart={exe} daemon\n\
         Restart=on-failure\n\
         RestartSec=2\n\
         \n\
         [Install]\n\
         WantedBy=graphical-session.target\n"
    )
}

fn render_desktop(exe: &Path) -> String {
    let exe = exe.display();
    let app_id = crate::APP_ID;
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=imla\n\
         GenericName=Voice dictation\n\
         Comment=Speak, pause, and your words are typed where the cursor is\n\
         Exec={exe} daemon\n\
         Icon={app_id}\n\
         Terminal=false\n\
         NoDisplay=true\n\
         Categories=Utility;Accessibility;\n"
    )
}

pub fn install() -> Result<()> {
    let exe = std::env::current_exe()
        .context("finding current imla binary")?
        .canonicalize()
        .context("resolving imla binary path")?;

    let unit = systemd_unit_path();
    let desktop = desktop_file_path();
    let icon = icon_file_path();

    write_file(&unit, &render_service(&exe))?;
    write_file(&desktop, &render_desktop(&exe))?;
    write_file(&icon, ICON_SVG)?;

    run_systemctl(&["--user", "daemon-reload"])?;
    run_systemctl(&["--user", "enable", "imla.service"])?;
    run_systemctl(&["--user", "restart", "imla.service"])?;

    println!("Installed and enabled imla.service:");
    println!("  binary:  {}", exe.display());
    println!("  service: {}", unit.display());
    println!("  desktop: {}", desktop.display());
    println!("  icon:    {}", icon.display());

    if OpenOptions::new().write(true).open("/dev/uinput").is_err() {
        println!(
            "Note: /dev/uinput is not writable by this user. On compositors without\n\
             virtual-keyboard (e.g. KDE Plasma), add yourself to the `input` group for\n\
             silent auto-paste: `sudo usermod -aG input $USER` (re-login to apply)."
        );
    }
    Ok(())
}

pub fn uninstall() -> Result<()> {
    let _ = Command::new("systemctl")
        .args(["--user", "disable", "--now", "imla.service"])
        .status();

    for path in [systemd_unit_path(), desktop_file_path(), icon_file_path()] {
        match std::fs::remove_file(&path) {
            Ok(()) => println!("Removed {}", path.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("removing {}", path.display())),
        }
    }
    let _ = run_systemctl(&["--user", "daemon-reload"]);
    println!("Uninstalled imla.service.");
    Ok(())
}

fn write_file(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
}

fn run_systemctl(args: &[&str]) -> Result<()> {
    let out = Command::new("systemctl")
        .args(args)
        .output()
        .context("running systemctl")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        bail!("systemctl {} failed: {stderr}", args.join(" "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_and_desktop_embed_absolute_exec() {
        let exe = Path::new("/home/alice/.local/bin/imla");
        let unit = render_service(exe);
        assert!(unit.contains("ExecStart=/home/alice/.local/bin/imla daemon"));
        assert!(unit.contains("WantedBy=graphical-session.target"));
        let desktop = render_desktop(exe);
        assert!(desktop.contains("Exec=/home/alice/.local/bin/imla daemon"));
    }
}
