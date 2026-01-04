# Batch evaluation script for multiple models
# Supported models: gemini-3-flash-preview, claude-opus-4-5-20251101-c, glm-4.5, deepseek-chat

param(
    [int]$Workers = 10,
    [string]$DataDir = "data",
    [string]$CriticDir = "data/critic"
)

# Models to evaluate
$Models = @(
    "gemini-3-flash-preview",
    "claude-opus-4-5-20251101-c", 
    "glm-4.5",
    "deepseek-chat"
)

# Create necessary directories
if (-not (Test-Path $CriticDir)) {
    New-Item -ItemType Directory -Path $CriticDir -Force
}

Write-Host "==================================================" -ForegroundColor Green
Write-Host "Batch Model Evaluation Script Started" -ForegroundColor Green
Write-Host "Workers: $Workers" -ForegroundColor Yellow
Write-Host "Data Directory: $DataDir" -ForegroundColor Yellow
Write-Host "Critic Directory: $CriticDir" -ForegroundColor Yellow
Write-Host "Models to evaluate: $($Models -join ', ')" -ForegroundColor Yellow
Write-Host "==================================================" -ForegroundColor Green

# Record start time
$StartTime = Get-Date
Write-Host "Start Time: $StartTime" -ForegroundColor Cyan

# Evaluate each model sequentially
foreach ($Model in $Models) {
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Green
    Write-Host "Evaluating Model: $Model" -ForegroundColor Green
    Write-Host "==================================================" -ForegroundColor Green
    
    $ModelStartTime = Get-Date
    
    try {
        # Run question evaluation
        Write-Host "Running question evaluation..." -ForegroundColor Yellow
        $Result = python src/question_critic.py --model $Model --workers $Workers
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Model $Model evaluation failed, exit code: $LASTEXITCODE" -ForegroundColor Red
            continue
        }
        
        # Run result analysis
        Write-Host "Generating analysis report..." -ForegroundColor Yellow
        $Result = python src/result_analyzer.py --model $Model
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Model $Model analysis failed, exit code: $LASTEXITCODE" -ForegroundColor Red
        } else {
            Write-Host "Model $Model analysis completed" -ForegroundColor Green
        }
        
    } catch {
        Write-Host "Error processing model $Model : $($_.Exception.Message)" -ForegroundColor Red
    }
    
    $ModelEndTime = Get-Date
    $ModelDuration = $ModelEndTime - $ModelStartTime
    Write-Host "Model $Model processing completed, duration: $($ModelDuration.ToString('hh\:mm\:ss'))" -ForegroundColor Cyan
}

# Generate comprehensive comparison report
Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host "Generating comprehensive comparison report" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green

try {
    $Result = python src/result_analyzer.py
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Comprehensive comparison report generated" -ForegroundColor Green
    } else {
        Write-Host "Comprehensive comparison report failed, exit code: $LASTEXITCODE" -ForegroundColor Red
    }
} catch {
    Write-Host "Error generating comprehensive comparison report: $($_.Exception.Message)" -ForegroundColor Red
}

# Calculate total duration
$EndTime = Get-Date
$TotalDuration = $EndTime - $StartTime

Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host "Batch evaluation task completed" -ForegroundColor Green
Write-Host "Start Time: $StartTime" -ForegroundColor Cyan
Write-Host "End Time: $EndTime" -ForegroundColor Cyan
Write-Host "Total Duration: $($TotalDuration.ToString('hh\:mm\:ss'))" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Green

# Display generated files
Write-Host ""
Write-Host "Generated files:" -ForegroundColor Yellow
Get-ChildItem $CriticDir -File | ForEach-Object {
    Write-Host "  - $($_.Name)" -ForegroundColor White
}

Write-Host ""
Write-Host "Evaluation results saved in: $CriticDir" -ForegroundColor Yellow
Write-Host "View comparison report: $CriticDir\comparison_report.md" -ForegroundColor Yellow
