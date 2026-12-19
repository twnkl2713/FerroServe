Write-Output ""
Write-Output "=== Concurrent test (3 requests launched together) ==="

$concurrentBody = "bench_body.json"
$url = "http://127.0.0.1:3000/generate"

$swC = [System.Diagnostics.Stopwatch]::StartNew()
$procs = @()
for ($i = 0; $i -lt 3; $i++) {
    $args = @(
        "-s",
        "-X", "POST",
        $url,
        "-H", "Content-Type:application/json",
        "--data-binary", "@$concurrentBody"
    )
    $procs += Start-Process -PassThru -NoNewWindow -FilePath "curl.exe" -ArgumentList $args
}
$procs | ForEach-Object { $_.WaitForExit() }
$swC.Stop()
$concurrentWall = $swC.ElapsedMilliseconds

Write-Output ("concurrent_wall_ms: {0}" -f $concurrentWall)
if ($medianElapsed -gt 0) {
    $ratio = [math]::Round($concurrentWall / $medianElapsed, 2)
    Write-Output ("ratio concurrent/single: {0}x (1.0 = fully parallel, 3.0 = fully serialized)" -f $ratio)
}