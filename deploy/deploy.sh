#!/usr/bin/env bash
# Deploy Rock Climb Beta to AWS: the API on Lambda, the page on S3 + CloudFront.
#
#   ./deploy/deploy.sh            # build + push the image, update Lambda, upload the page
#   ./deploy/deploy.sh --site     # only upload the page (web/ + examples/)
#
# Needs Docker (with buildx) and the AWS CLI logged in. One-time setup is in deploy/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."

REGION=us-east-2
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/rock-climb-beta
FUNCTION=rock-climb-beta
BUCKET=rockclimbbeta-site
DISTRIBUTION=E3GD0LQXYGQV8U

if [[ "${1:-}" != "--site" ]]; then
  # Example results are baked into the image so the examples load instantly on a cold start.
  .venv/bin/python scripts/precompute_examples.py
  TAG=$(git rev-parse --short HEAD)-$(date +%Y%m%d%H%M)
  aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "${REPO%%/*}"
  # Lambda only accepts plain Docker manifests: no provenance/SBOM attestations.
  docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t "$REPO:$TAG" --push .
  aws lambda update-function-code --function-name $FUNCTION --image-uri "$REPO:$TAG" --region $REGION \
    --query LastUpdateStatus --output text
  aws lambda wait function-updated-v2 --function-name $FUNCTION --region $REGION
  echo "Lambda now runs $TAG"
fi

# The page: index.html at the root, web/ under /static, example photos under /examples.
aws s3 cp web/index.html s3://$BUCKET/index.html --cache-control no-cache --only-show-errors
aws s3 sync web/ s3://$BUCKET/static/ --exclude index.html --exclude game/mascot-options.html --delete --cache-control no-cache --only-show-errors
aws s3 sync examples/ s3://$BUCKET/examples/ --exclude "*.json" --exclude ".*" --delete \
  --cache-control "public, max-age=86400" --only-show-errors
aws cloudfront create-invalidation --distribution-id $DISTRIBUTION --paths "/*" \
  --query Invalidation.Status --output text
# Wake the new version up so the first visitor doesn't wait for the models to load.
curl -s --max-time 90 https://rockclimbbeta.ca/api/warm >/dev/null || true
echo "Deployed: https://rockclimbbeta.ca"
