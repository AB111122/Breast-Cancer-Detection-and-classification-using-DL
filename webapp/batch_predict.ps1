param(
    [string]$InputDirectory = "images_in",
    [string]$GroundTruthFile = "labels.json",
    [string]$OutputPredictionDirectory = "images_pred",
    [string]$OutputGroundTruthDirectory = "images_gt",
    [string]$ApiUrl = "http://localhost:33517/api/v1/predict"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $InputDirectory -PathType Container)) {
    throw "Input directory not found: $InputDirectory"
}

New-Item -ItemType Directory -Force -Path $OutputPredictionDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $OutputGroundTruthDirectory | Out-Null

$images = Get-ChildItem -LiteralPath $InputDirectory -File |
    Where-Object { $_.Extension -match '^\.(jpg|jpeg|png)$' }

if (-not $images) {
    Write-Host "No JPG, JPEG, or PNG images found in $InputDirectory."
    exit 0
}

foreach ($image in $images) {
    $curlArguments = @(
        "-sS",
        "-X", "POST",
        "-F", "file=@$($image.FullName)"
    )

    if (Test-Path -LiteralPath $GroundTruthFile -PathType Leaf) {
        $groundTruthPath = (Resolve-Path -LiteralPath $GroundTruthFile).Path
        $curlArguments += @("-F", "gt_file=@$groundTruthPath")
    }

    $responseText = & curl.exe @curlArguments $ApiUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Request failed for $($image.Name) (curl exit code $LASTEXITCODE)."
    }

    try {
        $response = $responseText | ConvertFrom-Json
    }
    catch {
        throw "The API returned invalid JSON for $($image.Name): $_"
    }

    if ($response.status -ne "success") {
        throw "API error for $($image.Name): $($response.message)"
    }

    $predictionPath = Join-Path $OutputPredictionDirectory "$($image.BaseName)_prediction.jpg"
    [System.IO.File]::WriteAllBytes(
        $predictionPath,
        [Convert]::FromBase64String($response.data.inferred_image)
    )

    if ($response.data.ground_truth_image) {
        $groundTruthOutputPath = Join-Path $OutputGroundTruthDirectory "$($image.BaseName)_ground_truth.jpg"
        [System.IO.File]::WriteAllBytes(
            $groundTruthOutputPath,
            [Convert]::FromBase64String($response.data.ground_truth_image)
        )
    }

    Write-Host "Processed: $($image.Name)"
}
