$ErrorActionPreference = 'Stop'
$zig = "zig"
$srcDir = ".\capture_runtime\src"
$outDll = ".\capture_runtime\mods\ResearchGBuffer.dll"
$objDir = "$srcDir\obj"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

Write-Host "=== Compiling MinHook C sources ==="
$cFiles = @(
    "$srcDir\minhook\buffer.c",
    "$srcDir\minhook\hook.c",
    "$srcDir\minhook\trampoline.c",
    "$srcDir\minhook\hde\hde64.c"
)
$objs = @()
foreach ($cf in $cFiles) {
    $name = [IO.Path]::GetFileNameWithoutExtension($cf)
    $obj = "$objDir\$name.o"
    & $zig cc -target x86_64-windows-gnu -O2 -I"$srcDir\minhook" -I"$srcDir\minhook\hde" -c $cf -o $obj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling $cf" }
    $objs += $obj
}

Write-Host "=== Compiling & Linking ResearchGBuffer.dll ==="
& $zig c++ -target x86_64-windows-gnu -std=c++20 -O2 -shared `
    -I"$srcDir" -I"$srcDir\minhook" `
    "$srcDir\ResearchGBuffer.cpp" @objs `
    -static-libgcc -static-libstdc++ `
    -ld3d12 -ldxgi -lgdi32 -luser32 -lole32 -luuid `
    -o $outDll
if ($LASTEXITCODE -ne 0) { throw "Failed linking ResearchGBuffer.dll" }

Get-Item $outDll | Select-Object FullName, Length, LastWriteTime | Format-Table -AutoSize
Write-Host "BUILD SUCCESSFUL!"
