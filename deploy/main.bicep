// Everything the damage classifier needs on Azure. Run by deploy/azure.sh, in two passes:
//   deployApp=false  registry, file share, logs and the Container Apps environment
//   deployApp=true   also the API and the nightly retraining job (needs the image to exist)

param location string = resourceGroup().location
param deployApp bool = false
param imageTag string = 'latest'

// Kept at 1 so Kobo's webhook never waits for a container to start (roughly 40 euro/month).
// 0 costs almost nothing, but the first submission after a quiet period then waits ~1 minute.
param minReplicas int = 1

param koboUrl string = 'https://kobo.ifrc.org'
param koboAssetUid string
@secure()
param koboToken string
@secure()
param webhookApiKey string

// Registry and storage account names must be unique across Azure: add a suffix from the group.
var suffix = uniqueString(resourceGroup().id)
var name = 'damage-classifier'

// --- Shared resources ---

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'damageclassifier${suffix}'
  location: location
  sku: { name: 'Basic' }
  // Admin login lets the container app pull images without extra role assignments.
  properties: { adminUserEnabled: true }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'damageclass${suffix}'
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: { minimumTlsVersion: 'TLS1_2' }
}

// Holds models/ (trained classifiers) and data/ (labels and cached embeddings for retraining).
resource share 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  name: '${storage.name}/default/${name}'
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: name
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: name
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource environmentStorage 'Microsoft.App/managedEnvironments/storages@2024-03-01' = {
  parent: environment
  name: 'files'
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: name
      accessMode: 'ReadWrite'
    }
  }
}

// --- What the API and the job share: image, secrets, settings, the file share ---

var image = '${registry.properties.loginServer}/${name}:${imageTag}'

var registries = [
  {
    server: registry.properties.loginServer
    username: registry.listCredentials().username
    passwordSecretRef: 'registry-password'
  }
]

var secrets = [
  { name: 'registry-password', value: registry.listCredentials().passwords[0].value }
  { name: 'kobo-token', value: koboToken }
  { name: 'webhook-api-key', value: webhookApiKey }
]

var env = [
  { name: 'KOBO_URL', value: koboUrl }
  { name: 'KOBO_ASSET_UID', value: koboAssetUid }
  { name: 'KOBO_TOKEN', secretRef: 'kobo-token' }
  { name: 'WEBHOOK_API_KEY', secretRef: 'webhook-api-key' }
  { name: 'MODELS_DIR', value: '/mnt/files/models' }
  { name: 'DATA_DIR', value: '/mnt/files/data' }
]

var volumes = [{ name: 'files', storageType: 'AzureFile', storageName: environmentStorage.name }]
var volumeMounts = [{ volumeName: 'files', mountPath: '/mnt/files' }]

// SigLIP 2 needs ~1.5 GB of memory; 4 GB leaves room for photos and the retraining.
var resources = { cpu: json('2.0'), memory: '4Gi' }

// --- The API: receives Kobo's webhook ---

resource api 'Microsoft.App/containerApps@2024-03-01' = if (deployApp) {
  name: name
  location: location
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      ingress: { external: true, targetPort: 8000 }
      registries: registries
      secrets: secrets
    }
    template: {
      containers: [{ name: name, image: image, env: env, resources: resources, volumeMounts: volumeMounts }]
      // One replica: the model is loaded in memory, and the expected load is a few photos a minute.
      scale: { minReplicas: minReplicas, maxReplicas: 1 }
      volumes: volumes
    }
  }
}

// --- The nightly retraining job: learns from the reviews done in Kobo ---

resource learnJob 'Microsoft.App/jobs@2024-03-01' = if (deployApp) {
  name: '${name}-learn'
  location: location
  properties: {
    environmentId: environment.id
    configuration: {
      triggerType: 'Schedule'
      scheduleTriggerConfig: { cronExpression: '0 1 * * *' } // 01:00 UTC, every night
      replicaTimeout: 3600
      replicaRetryLimit: 0
      registries: registries
      secrets: secrets
    }
    template: {
      containers: [
        {
          name: '${name}-learn'
          image: image
          command: ['python', '-m', 'damage_classifier.pipeline', 'learn', '/mnt/files/data/crisismmd']
          env: env
          resources: resources
          volumeMounts: volumeMounts
        }
      ]
      volumes: volumes
    }
  }
}

output registryName string = registry.name
output storageName string = storage.name
output shareName string = name
output webhookUrl string = deployApp ? 'https://${api!.properties.configuration.ingress.fqdn}/webhook/kobo' : ''
