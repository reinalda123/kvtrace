; Installer for the kvtrace v2.0 desktop & CLI application (Rust unified binary).
; Build: installer\build_installer.ps1  ->  dist\installer\kvtrace-<version>-setup.exe
; Per-user install by default (no admin needed); the setup can be switched to all users in its first page.

#define AppName "kvtrace"
#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif
#define AppExe "kvtrace.exe"

[Setup]
AppId={{81AB0521-BADD-4A8C-AD34-76D672C833E6}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=kvtrace
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist\installer
OutputBaseFilename={#AppName}-{#AppVersion}-setup
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=6
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName} {#AppVersion}
CreateUninstallRegKey=not IsSandboxTest
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Check: not IsSandboxTest

[Dirs]
Name: "{app}\models"

[Files]
Source: "..\dist\kvtrace\kvtrace.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\kvtrace\onnxruntime.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\kvtrace\onnxruntime_providers_shared.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\dist\kvtrace\models\flat3x.onnx"; DestDir: "{app}\models"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; Check: not IsSandboxTest
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"; Check: not IsSandboxTest
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon; Check: not IsSandboxTest
Name: "{app}\_shortcuts\{#AppName}"; Filename: "{app}\{#AppExe}"; Check: IsSandboxTest

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"; Check: not IsSandboxTest

[UninstallDelete]
Type: dirifempty; Name: "{app}\models"
Type: dirifempty; Name: "{app}\_shortcuts"
Type: dirifempty; Name: "{app}"

[Code]
function IsSandboxTest: Boolean;
begin
  Result := ExpandConstant('{param:SANDBOX|0}') = '1';
end;
