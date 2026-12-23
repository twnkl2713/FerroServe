
# FerroServe Phase 5 Benchmark
# Start the release server in another PowerShell window first.

Add-Type -AssemblyName System.Net.Http
$ErrorActionPreference = "Stop"

$endpoint = "http://127.0.0.1:3000/generate/stream"
$processName = "ferroserve"

$prompt = "Explain the difference between machine learning and deep learning. Describe how neural networks learn through training, and give one practical real-world application of each."

$warmupTokens = 5
$tokensPerTrial = 20
$trialCount = 3

$client = [System.Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromMinutes(10)

function Get-Percentile {
    param([double[]]$Values, [double]$Percentile)

    if ($Values.Count -eq 0) { return 0.0 }

    $sorted = @($Values | Sort-Object)
    $index = [Math]::Ceiling(
        ($Percentile / 100) * $sorted.Count
    ) - 1

    $index = [Math]::Max(0, $index)
    $index = [Math]::Min($index, $sorted.Count - 1)

    return [double]$sorted[$index]
}

function Invoke-Benchmark {
    param([int]$MaxTokens, [string]$Name)

    $body = @{
        prompt = $prompt
        max_new_tokens = $MaxTokens
    } | ConvertTo-Json -Compress

    $content = [System.Net.Http.StringContent]::new(
        $body,
        [System.Text.Encoding]::UTF8,
        "application/json"
    )

    $request = [System.Net.Http.HttpRequestMessage]::new(
        [System.Net.Http.HttpMethod]::Post,
        $endpoint
    )
    $request.Content = $content

    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $response = $null
    $reader = $null

    $tokenTimes = [System.Collections.Generic.List[double]]::new()
    $peakMemoryMB = 0.0
    $eventName = ""

    try {
        $response = $client.SendAsync(
            $request,
            [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead
        ).GetAwaiter().GetResult()

        $response.EnsureSuccessStatusCode()

        $stream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
        $reader = [System.IO.StreamReader]::new($stream)

        while (-not $reader.EndOfStream) {
            $line = $reader.ReadLine()

            if ($null -eq $line) { continue }

            if ($line.StartsWith("event:")) {
                $eventName = $line.Substring(6).Trim()
                continue
            }

            if (-not $line.StartsWith("data:")) { continue }

            $data = $line.Substring(5).Trim()

            if ($eventName -eq "token") {
                $tokenTimes.Add($clock.Elapsed.TotalMilliseconds)

                $process = Get-Process -Name $processName -ErrorAction SilentlyContinue

                if ($null -ne $process) {
                    $memory = ($process | Measure-Object WorkingSet64 -Sum).Sum / 1MB

                    if ($memory -gt $peakMemoryMB) {
                        $peakMemoryMB = $memory
                    }
                }
            }
            elseif ($eventName -eq "done") {
                break
            }
            elseif ($eventName -eq "error") {
                throw "Server SSE error: $data"
            }
        }

        $clock.Stop()

        $count = $tokenTimes.Count

        if ($count -eq 0) {
            throw "No token events received. Check the endpoint and SSE format."
        }

        $intervals = [System.Collections.Generic.List[double]]::new()

        for ($i = 1; $i -lt $count; $i++) {
            $intervals.Add(
                $tokenTimes[$i] - $tokenTimes[$i - 1]
            )
        }

        $seconds = $clock.Elapsed.TotalSeconds

        return [pscustomobject]@{
            Trial = $Name
            Tokens = $count
            TTFT_ms = [Math]::Round($tokenTimes[0], 2)
            TotalSeconds = [Math]::Round($seconds, 3)
            Throughput = [Math]::Round($count / $seconds, 3)
            P50_ms = [Math]::Round(
                (Get-Percentile $intervals.ToArray() 50), 2
            )
            P95_ms = [Math]::Round(
                (Get-Percentile $intervals.ToArray() 95), 2
            )
            PeakMemoryMB = [Math]::Round($peakMemoryMB, 2)
            Intervals = @($intervals.ToArray())
        }
    }
    finally {
        if ($null -ne $reader) { $reader.Dispose() }
        if ($null -ne $response) { $response.Dispose() }

        $request.Dispose()
        $content.Dispose()
    }
}

try {
    Write-Host "`n===== FERROSERVE BENCHMARK =====" -ForegroundColor Cyan

    Write-Host "`nRunning warmup..." -ForegroundColor Yellow

    $null = Invoke-Benchmark $warmupTokens "Warmup"

    Write-Host "Warmup completed."

    $results = @()
    $allIntervals = [System.Collections.Generic.List[double]]::new()

    for ($i = 1; $i -le $trialCount; $i++) {

        Write-Host "`nRunning trial $i..." -ForegroundColor Yellow

        $result = Invoke-Benchmark $tokensPerTrial "Trial $i"

        $results += $result

        foreach ($interval in $result.Intervals) {
            $allIntervals.Add([double]$interval)
        }

        $result |
            Select-Object Trial, Tokens, TTFT_ms, TotalSeconds,
                Throughput, P50_ms, P95_ms, PeakMemoryMB |
            Format-List
    }

    $averageThroughput = (
        $results | Measure-Object Throughput -Average
    ).Average

    $maximumMemory = (
        $results | Measure-Object PeakMemoryMB -Maximum
    ).Maximum

    $p50 = Get-Percentile $allIntervals.ToArray() 50
    $p95 = Get-Percentile $allIntervals.ToArray() 95

    Write-Host "`n===== SUMMARY =====" -ForegroundColor Green

    Write-Host "Average throughput: $([Math]::Round($averageThroughput,3)) tokens/sec"
    Write-Host "Inter-token p50: $([Math]::Round($p50,2)) ms"
    Write-Host "Inter-token p95: $([Math]::Round($p95,2)) ms"
    Write-Host "Maximum sampled memory: $([Math]::Round($maximumMemory,2)) MB"

    $csvPath = Join-Path $PSScriptRoot "ferroserve_results.csv"

    $results |
        Select-Object Trial, Tokens, TTFT_ms, TotalSeconds,
            Throughput, P50_ms, P95_ms, PeakMemoryMB |
        Export-Csv -NoTypeInformation -Path $csvPath

    Write-Host "`nResults saved to $csvPath"
}
finally {
    $client.Dispose()
}