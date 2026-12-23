# EC-h-Louvain Unified Pipeline Runner
# Run this script from the src directory: uv run pwsh run-test.ps1

function Invoke-Step {
    python -m ec_h_louvain @args
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ec-h-louvain $args failed with exit code $LASTEXITCODE"
        exit 1
    }
}

Write-Host "[1/7] Generating hypergraph..."
Invoke-Step hypergraph

Write-Host "[2/7] Generating 2-section graph..."
Invoke-Step two-section

# Node2Vec pipeline
Write-Host "[3/7] Node2Vec pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step embed node2vec
Invoke-Step kmeans node2vec
Invoke-Step ec-louvain node2vec

# DeepWalk pipeline
Write-Host "[4/7] DeepWalk pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step embed deepwalk
Invoke-Step kmeans deepwalk
Invoke-Step ec-louvain deepwalk

# Hyper2Vec pipeline
Write-Host "[5/7] Hyper2Vec pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step embed hyper2vec
Invoke-Step kmeans hyper2vec
Invoke-Step ec-louvain hyper2vec

# Pure h-louvain
Write-Host "[6/7] Pure h-louvain on hyperedges"
if (Test-Path "h-louvain/h_louvain.py") {
    Invoke-Step h-louvain
} else {
    Write-Host "Skipped: h-louvain is not installed, see usage.md"
}

# Pure louvain
Write-Host "[7/7] Pure louvain on hyperedges"
Invoke-Step louvain

Write-Host "All EC-h-Louvain pipelines completed!"