$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Data = Join-Path $Root "data"
$Zip = Join-Path $Data "maestro-v3.0.0.zip"
$Log = Join-Path $Data "maestro_full_download.log"
$Url = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
$ExpectedSha256 = "6680fea5be2339ea15091a249fbd70e49551246ddbd5ca50f1b2352c08c95291"

New-Item -ItemType Directory -Force -Path $Data | Out-Null

"[$(Get-Date -Format o)] Starting/resuming MAESTRO full-audio download" | Tee-Object -FilePath $Log -Append
"URL: $Url" | Tee-Object -FilePath $Log -Append
"ZIP: $Zip" | Tee-Object -FilePath $Log -Append

& curl.exe --fail --location --continue-at - --retry 10 --retry-delay 10 --silent --show-error --output $Zip $Url 2>&1 |
    Tee-Object -FilePath $Log -Append

if ($LASTEXITCODE -ne 0) {
    throw "curl failed with exit code $LASTEXITCODE"
}

"[$(Get-Date -Format o)] Download complete; computing SHA256" | Tee-Object -FilePath $Log -Append
$Hash = (Get-FileHash -Algorithm SHA256 -Path $Zip).Hash.ToLowerInvariant()
"SHA256: $Hash" | Tee-Object -FilePath $Log -Append

if ($Hash -ne $ExpectedSha256) {
    throw "SHA256 mismatch. Expected $ExpectedSha256 but got $Hash"
}

"[$(Get-Date -Format o)] Hash verified; extracting archive to $Data" | Tee-Object -FilePath $Log -Append
Expand-Archive -LiteralPath $Zip -DestinationPath $Data -Force

$WavCount = (Get-ChildItem -Path (Join-Path $Data "maestro-v3.0.0") -Recurse -File -Include *.wav | Measure-Object).Count
"[$(Get-Date -Format o)] Extraction complete; wav files found: $WavCount" | Tee-Object -FilePath $Log -Append
