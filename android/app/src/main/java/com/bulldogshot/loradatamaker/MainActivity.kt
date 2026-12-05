package com.bulldogshot.loradatamaker

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.bulldogshot.loradatamaker.core.NativeCoreRepository
import com.bulldogshot.loradatamaker.ui.WorkspaceApp
import com.bulldogshot.loradatamaker.ui.theme.LdmTheme

class MainActivity : ComponentActivity() {
    private val workspaceViewModel: WorkspaceViewModel by viewModels {
        WorkspaceViewModelFactory(
            (application as LoraDataMakerApplication).nativeCore,
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 410)
        }

        setContent {
            LdmTheme {
                val state = workspaceViewModel.uiState.collectAsStateWithLifecycle().value
                val runtimeStatus = BackendState.status.collectAsStateWithLifecycle().value
                val tracePath = runtimeStatus.traceFile
                    ?: InstallTrace.latestFile(this@MainActivity)?.absolutePath

                WorkspaceApp(
                    viewModel = workspaceViewModel,
                    state = state,
                    runtimeStatus = runtimeStatus,
                    traceFilePath = tracePath,
                    onInstallRuntime = {
                        val intent = Intent(this@MainActivity, BackendService::class.java)
                            .setAction(BackendService.ACTION_INSTALL)
                        ContextCompat.startForegroundService(this@MainActivity, intent)
                    },
                    onCancelOperation = {
                        val intent = Intent(this@MainActivity, BackendService::class.java)
                            .setAction(BackendService.ACTION_STOP)
                        startService(intent)
                    },
                    onStartScrape = { datasetId, query, backend, count ->
                        val intent = Intent(this@MainActivity, BackendService::class.java).apply {
                            action = BackendService.ACTION_SCRAPE
                            putExtra(BackendService.EXTRA_DATASET_ID, datasetId)
                            putExtra(BackendService.EXTRA_QUERY, query)
                            putExtra(BackendService.EXTRA_BACKEND, backend)
                            putExtra(BackendService.EXTRA_COUNT, count)
                        }
                        ContextCompat.startForegroundService(this@MainActivity, intent)
                    },
                    onShareTrace = { shareInstallerTrace() },
                    onRunPipeline = { datasetId, datasetName, arguments ->
                        val intent = Intent(this@MainActivity, BackendService::class.java).apply {
                            action = BackendService.ACTION_PIPELINE
                            putExtra(BackendService.EXTRA_DATASET_ID, datasetId)
                            putExtra(BackendService.EXTRA_DATASET_NAME, datasetName)
                            putStringArrayListExtra(
                                BackendService.EXTRA_CLI_ARGUMENTS,
                                ArrayList(arguments),
                            )
                        }
                        ContextCompat.startForegroundService(this@MainActivity, intent)
                    },
                    onStartWebUi = {
                        val intent = Intent(this@MainActivity, BackendService::class.java)
                            .setAction(BackendService.ACTION_WEB_START)
                        ContextCompat.startForegroundService(this@MainActivity, intent)
                    },
                    onStopWebUi = {
                        val intent = Intent(this@MainActivity, BackendService::class.java)
                            .setAction(BackendService.ACTION_WEB_STOP)
                        startService(intent)
                    },
                )
            }
        }
    }

    private fun shareInstallerTrace() {
        val trace = InstallTrace.latestFile(this) ?: return
        val uri = FileProvider.getUriForFile(
            this,
            packageName + ".fileprovider",
            trace,
        )
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "application/x-ndjson"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Share installer diagnostics"))
    }
}

private class WorkspaceViewModelFactory(
    private val repository: NativeCoreRepository,
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        if (modelClass.isAssignableFrom(WorkspaceViewModel::class.java)) {
            return WorkspaceViewModel(repository) as T
        }
        throw IllegalArgumentException("Unknown ViewModel class: " + modelClass.name)
    }
}
