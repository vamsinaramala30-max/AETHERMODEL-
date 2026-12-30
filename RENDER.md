# Deploy on Render (Free)

1. Push this folder to a new branch of your repo.
2. Render: New > Web Service > your repo and branch > Runtime: Docker > Free.
3. Environment: add AETHER_MODEL_API_KEY (32+ characters, random).
4. Health check path: /health

Test (replace URL and KEY):

    curl URL/health
    curl -X POST URL/v1/docs -H "X-Aether-Model-Key: KEY" -H "Content-Type: application/json" \
      -d '{"user_id":"me","title":"Plan","text":"The launch is on Friday."}'
    curl -X POST URL/v1/docs/search -H "X-Aether-Model-Key: KEY" -H "Content-Type: application/json" \
      -d '{"user_id":"me","query":"when is the launch"}'
    curl -X POST URL/v1/generate -H "X-Aether-Model-Key: KEY" -H "Content-Type: application/json" \
      -d '{"user_id":"me","prompt":"Say hello in one sentence.","max_tokens":40}'

## Limits

- Documents are stored in a local file and are erased on restart or redeploy.
- /embedding and vector RAG are off in this build (no sentence-transformers).
  AETHER_BAC features that need embeddings will not work against it.
- The model has not been benchmarked for memory, speed or quality.
- Still open: agent routes lack rate/concurrency limits; task tools use one shared user.
- Do not use real multi-user data until those are fixed.
