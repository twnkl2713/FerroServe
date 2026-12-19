
Add-Type -AssemblyName System.Net.Http

$client = New-Object System.Net.Http.HttpClient

try {
    $body = @{
        prompt = "Explain how neural networks work."
        max_new_tokens = 50
    } | ConvertTo-Json -Compress

    $content = New-Object System.Net.Http.StringContent(
        $body,
        [System.Text.Encoding]::UTF8,
        "application/json"
    )

    $request = New-Object System.Net.Http.HttpRequestMessage(
        [System.Net.Http.HttpMethod]::Post,
        "http://127.0.0.1:3000/generate/stream"
    )
    $request.Content = $content

    $response = $client.SendAsync(
        $request,
        [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead
    ).GetAwaiter().GetResult()

    Write-Host "HTTP Status:" $response.StatusCode
    Write-Host "Streaming response:"

    $stream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $reader = New-Object System.IO.StreamReader($stream)

    while ($null -ne ($line = $reader.ReadLine())) {
        if ($line.StartsWith("data:")) {
            Write-Host ("[{0:HH:mm:ss.fff}] {1}" -f (Get-Date), $line)
        }
    }

    $reader.Dispose()
    $response.Dispose()
    $request.Dispose()
}
finally {
    $client.Dispose()
}
