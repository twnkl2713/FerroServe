
$jobs = @()

$prompts = @(
    "Explain operating systems in simple words.",
    "Explain how database indexes work."
)

foreach ($prompt in $prompts) {
    $jobs += Start-Job -ScriptBlock {
        param($prompt)

        $body = @{
            prompt = $prompt
            max_new_tokens = 40
        } | ConvertTo-Json -Compress

        $response = Invoke-RestMethod `
            -Uri "http://127.0.0.1:3000/generate" `
            -Method POST `
            -ContentType "application/json" `
            -Body $body

        return $response
    } -ArgumentList $prompt
}

Write-Host "Both requests submitted. Waiting for responses..."

$jobs | Wait-Job | Out-Null

foreach ($job in $jobs) {
    $result = Receive-Job $job

    Write-Host "`n-----------------------------"
    Write-Host "Generated response:"
    Write-Host $result.text
    Write-Host "Prompt tokens:" $result.prompt_tokens
    Write-Host "Generated tokens:" $result.generated_tokens
    Write-Host "Elapsed ms:" $result.elapsed_ms
}

$jobs | Remove-Job
