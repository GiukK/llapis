# cuda.ps1 <version> <folder>: installs only the parts of the CUDA Toolkit that the build needs,
# from NVIDIA's own list: 0.5 GB instead of the 3 GB of the installer.
param([Parameter(Mandatory)] [string] $Version, [Parameter(Mandatory)] [string] $Folder)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # the progress bar makes downloads ten times slower
$site = "https://developer.download.nvidia.com/compute/cuda/redist"
$list = Invoke-RestMethod "$site/redistrib_$Version.json"
New-Item -ItemType Directory -Force $Folder | Out-Null
foreach ($part in "cuda_nvcc", "cuda_crt", "cuda_cudart", "libnvvm", "cccl", "libcublas") {
    $file = $list.$part."windows-x86_64"
    $zip = Join-Path $Folder "$part.zip"
    Invoke-WebRequest "$site/$($file.relative_path)" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $file.sha256) {
        throw "$part is not the file that NVIDIA lists"
    }
    Expand-Archive $zip "$Folder\$part"
    # each part contains one folder, and their contents belong together
    Copy-Item "$Folder\$part\*\*" $Folder -Recurse -Force
    Remove-Item $zip, "$Folder\$part" -Recurse -Force
    "$part $($list.$part.version)"
}
"$Folder\bin" | Out-File $env:GITHUB_PATH -Append -Encoding utf8
"CUDA_PATH=$Folder" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
