$ErrorActionPreference="Stop"
$root=$PSScriptRoot
$priorTemp=$env:TEST_TMPDIR
$src=(Resolve-Path "$root/../fumiori-live-247/build/mozc-src/src").Path
$backup=Join-Path $root ("build/native-"+[guid]::NewGuid().ToString())
New-Item -ItemType Directory $backup | Out-Null
$files="ai_ranker_client.cc","ai_rewriter.cc","ai_rewriter_test.cc"
foreach($file in $files){Copy-Item "$src/rewriter/$file" $backup}
Push-Location $src
try {
 foreach($file in $files[0..1]){Copy-Item "$root/mozc/overlay/src/rewriter/$file" "$src/rewriter/$file"}
 Add-Content "$src/rewriter/ai_rewriter_test.cc" ([Environment]::NewLine+(Get-Content "$root/tests/repair_native.inc" -Raw -Encoding utf8)) -Encoding utf8
 $llvm=(Get-Item third_party/llvm).Target
 if(!$llvm){$llvm=(Resolve-Path third_party/llvm).Path}
 bazelisk build "--repo_env=BAZEL_LLVM=$llvm" //server:mozc_server_win //rewriter:ai_rewriter_test //session:session_handler_main --config=release_build --platforms=//:windows-x86_64 --jobs=6
 if ($LASTEXITCODE) {throw "Build failed"}
$bin=Join-Path (Get-Item "$src/bazel-out").Target "x64_windows-opt/bin"
$servers=@(Get-Item "$src/bazel-out/x64_windows-opt-ST-*/bin/server/mozc_server.exe.exe")
if($servers.Count -ne 1){throw 'Expected a single release server output'}
Copy-Item -LiteralPath $servers[0].FullName -Destination "$root/mozc/mozc_server.exe" -Force
(Get-Item "$root/mozc/mozc_server.exe").IsReadOnly=$false
if(Test-Path "$root/build/session275.exe"){Get-Process session275 -ErrorAction SilentlyContinue | Where-Object {$_.Path -eq "$root\build\session275.exe"} | Wait-Process}
Copy-Item "$bin/session/session_handler_main.exe" "$root/build/session275.exe" -Force
(Get-Item "$root/build/session275.exe").IsReadOnly=$false
$env:TEST_TMPDIR=$backup
& "$bin/rewriter/ai_rewriter_test.exe"
if ($LASTEXITCODE) {throw "Tests failed"}
} finally {
 $env:TEST_TMPDIR=$priorTemp
 foreach($file in $files){Copy-Item "$backup/$file" "$src/rewriter/$file"}
 Pop-Location
}

