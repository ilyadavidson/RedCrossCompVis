#!/usr/bin/env bash
# Put the damage classifier on Azure (Container Apps), or update it after a code change.
#
#   deploy/azure.sh setup     first time: everything, including uploading models and data
#   deploy/azure.sh update    after a code change: build a new image and roll it out
#   deploy/azure.sh upload    copy models/ and the training data to Azure again
#   deploy/azure.sh stop      switch the API off (no containers, almost no cost)
#   deploy/azure.sh start     switch it on again
#
# Needs: the Azure CLI, logged in (az login), and a filled-in .env (KOBO_TOKEN, KOBO_ASSET_UID,
# WEBHOOK_API_KEY). The image is built in the cloud, so Docker is not needed on this laptop.

set -euo pipefail

# The 510 subscription gives us one resource group (we are Owner of it, not of the subscription).
RESOURCE_GROUP="${RESOURCE_GROUP:-kobo-vision}"
LOCATION="${LOCATION:-westeurope}"
DATASET="crisismmd"  # the base training data the nightly job retrains on

# Read the secrets from .env without printing them.
set -a
source .env
set +a

# The image tag is the current git commit, so you can see which code is running.
IMAGE_TAG="$(git rev-parse --short HEAD)"


create_resource_group() {
  # Only create it if it doesn't exist: creating needs rights on the whole subscription.
  if [ "$(az group exists --name "$RESOURCE_GROUP")" = "false" ]; then
    az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none
  fi
}

# Deploy main.bicep. With deploy_app=false only the registry, storage and environment;
# with true also the API and the nightly job.
deploy() {
  local deploy_app="$1"
  az deployment group create \
    --resource-group "$RESOURCE_GROUP" \
    --template-file deploy/main.bicep \
    --parameters deployApp="$deploy_app" imageTag="$IMAGE_TAG" \
                 koboAssetUid="$KOBO_ASSET_UID" koboToken="$KOBO_TOKEN" \
                 webhookApiKey="$WEBHOOK_API_KEY" \
    --query properties.outputs --output json
}

output() {
  az deployment group show --resource-group "$RESOURCE_GROUP" --name main \
    --query "properties.outputs.$1.value" --output tsv
}

build_image() {
  # Builds the Dockerfile on Azure's machines from the code in this folder (takes ~10 minutes).
  az acr build --registry "$(output registryName)" --image "damage-classifier:$IMAGE_TAG" .
}

upload_models_and_data() {
  local storage share key
  storage="$(output storageName)"
  share="$(output shareName)"
  key="$(az storage account keys list --account-name "$storage" --query '[0].value' --output tsv)"

  # The trained classifiers.
  az storage directory create --account-name "$storage" --account-key "$key" \
    --share-name "$share" --name models --output none
  az storage file upload-batch --account-name "$storage" --account-key "$key" \
    --destination "$share/models" --source models --output none

  # For retraining only the labels and the cached embeddings are needed, not the photos.
  for folder in data "data/$DATASET" "data/$DATASET/embeddings"; do
    az storage directory create --account-name "$storage" --account-key "$key" \
      --share-name "$share" --name "$folder" --output none
  done
  az storage file upload --account-name "$storage" --account-key "$key" \
    --share-name "$share" --source "data/$DATASET/labels.csv" --path "data/$DATASET/labels.csv"
  az storage file upload-batch --account-name "$storage" --account-key "$key" \
    --destination "$share/data/$DATASET/embeddings" --source "data/$DATASET/embeddings" --output none
}

# The running version of the API. Deactivating it stops all containers; the setup stays.
latest_revision() {
  az containerapp show --resource-group "$RESOURCE_GROUP" --name damage-classifier \
    --query properties.latestRevisionName --output tsv
}

set_revision() {
  local action="$1"  # activate or deactivate
  az containerapp revision "$action" --resource-group "$RESOURCE_GROUP" \
    --name damage-classifier --revision "$(latest_revision)" --output none
}


case "${1:-}" in
  setup)
    create_resource_group
    deploy false              # registry, storage, environment
    upload_models_and_data
    build_image
    deploy true               # the API and the nightly job
    echo "Webhook URL for Kobo's REST Service: $(output webhookUrl)"
    ;;
  update)
    build_image
    deploy true
    ;;
  upload)
    upload_models_and_data
    ;;
  stop)
    set_revision deactivate
    ;;
  start)
    set_revision activate
    echo "Webhook URL for Kobo's REST Service: $(output webhookUrl)"
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 1
    ;;
esac
