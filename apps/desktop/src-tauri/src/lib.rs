#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
    sync::Mutex,
};
#[derive(Default)]
struct Service(Mutex<Option<(Child, serde_json::Value)>>);

#[tauri::command]
async fn connect(state: tauri::State<'_, Service>) -> Result<serde_json::Value, String> {
    let mut slot = state.0.lock().map_err(|_| "Session unavailable")?;
    if let Some((child, session)) = slot.as_mut() {
        if matches!(child.try_wait(), Ok(None)) {
            return Ok(session.clone());
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap();
    let mut cmd = Command::new(root.join(".venv-desktop/Scripts/python.exe"));
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let mut child = cmd
        .arg(root.join("backend/station.py"))
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    let session: serde_json::Value = serde_json::from_str(&line).map_err(
        |_| "Cannot start local inference. Check the desktop environment and model files.",
    )?;
    *slot = Some((child, session.clone()));
    Ok(session)
}

pub fn run() {
    tauri::Builder::default()
        .manage(Service::default())
        .invoke_handler(tauri::generate_handler![connect])
        .run(tauri::generate_context!())
        .expect("error while building InspectAI");
}
