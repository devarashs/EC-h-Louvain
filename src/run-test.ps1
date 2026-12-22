# EC-h-Louvain Unified Pipeline Runner
# Run this script from the src directory: uv run pwsh run-test.ps1

function Invoke-Step($module) {
    python -m $module
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$module failed with exit code $LASTEXITCODE"
        exit 1
    }
}

Write-Host "[1/7] Generating hypergraph..."
Invoke-Step scripts.hypergraph.generate_hypergraph

Write-Host "[2/7] Generating 2-section graph..."
Invoke-Step scripts.hypergraph.generate_2_section_graph

# Node2Vec pipeline
Write-Host "[3/7] Node2Vec pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step scripts.vector.create_Node2Vec_embeddings
Invoke-Step scripts.partition.node2vec_kmeans_partition
Invoke-Step scripts.community-detection.run-ec-louvain_node2vec

# DeepWalk pipeline
Write-Host "[4/7] DeepWalk pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step scripts.vector.create_deepwalk_embeddings
Invoke-Step scripts.partition.deepwalk_kmeans_partition
Invoke-Step scripts.community-detection.run-ec-louvain_deepwalk

# Hyper2Vec pipeline
Write-Host "[5/7] Hyper2Vec pipeline: embeddings, kmeans, EC-Louvain"
Invoke-Step scripts.vector.create_hyper2vec_embeddings
Invoke-Step scripts.partition.hyper2vec_kmeans_partition
Invoke-Step scripts.community-detection.run-ec-louvain_hyper2vec

# Pure h-louvain
Write-Host "[6/7] Pure h-louvain on hyperedges"
if (Test-Path "h-louvain/h_louvain.py") {
    Invoke-Step scripts.community-detection.run-h-louvain
} else {
    Write-Host "Skipped: h-louvain is not installed, see usage.md"
}

# Pure louvain
Write-Host "[7/7] Pure louvain on hyperedges"
Invoke-Step scripts.community-detection.run-louvain

Write-Host "All EC-h-Louvain pipelines completed!"