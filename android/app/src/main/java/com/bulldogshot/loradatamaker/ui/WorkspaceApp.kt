package com.bulldogshot.loradatamaker.ui

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Dashboard
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.TravelExplore
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.adaptive.navigationsuite.NavigationSuiteDefaults
import androidx.compose.material3.adaptive.navigationsuite.NavigationSuiteScaffold
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.navigation3.runtime.NavKey
import androidx.navigation3.runtime.entryProvider
import androidx.navigation3.ui.NavDisplay
import com.bulldogshot.loradatamaker.BackendPhase
import com.bulldogshot.loradatamaker.BackendStatus
import com.bulldogshot.loradatamaker.WorkspaceUiState
import com.bulldogshot.loradatamaker.WorkspaceViewModel

private sealed interface WorkspaceDestination : NavKey {
    val title: String
    val description: String
}

private data object OverviewDestination : WorkspaceDestination {
    override val title = "Overview"
    override val description = "Workspace overview"
}

private data object DatasetsDestination : WorkspaceDestination {
    override val title = "Datasets"
    override val description = "Dataset library"
}

private data object ScraperDestination : WorkspaceDestination {
    override val title = "Scraper"
    override val description = "Python image scraper"
}

private data object PipelineDestination : WorkspaceDestination {
    override val title = "Pipeline"
    override val description = "Processing and AI engines"
}

private data object StudioDestination : WorkspaceDestination {
    override val title = "Full Studio"
    override val description = "Complete dataset preparation workspace"
}

private data object SettingsDestination : WorkspaceDestination {
    override val title = "Settings"
    override val description = "Runtime settings and diagnostics"
}

@Composable
fun WorkspaceApp(
    viewModel: WorkspaceViewModel,
    state: WorkspaceUiState,
    runtimeStatus: BackendStatus,
    traceFilePath: String?,
    onInstallRuntime: () -> Unit,
    onCancelOperation: () -> Unit,
    onStartScrape: (String, String, String, Int) -> Unit,
    onShareTrace: () -> Unit,
    onRunPipeline: (String, String, List<String>) -> Unit,
    onStartWebUi: () -> Unit,
    onStopWebUi: () -> Unit,
) {
    val backStack = remember {
        mutableStateListOf<NavKey>(OverviewDestination)
    }
    val current = backStack.lastOrNull()

    LaunchedEffect(runtimeStatus.phase, runtimeStatus.message) {
        if (runtimeStatus.phase == BackendPhase.Ready &&
            runtimeStatus.message.startsWith("Scrape complete.")
        ) {
            viewModel.refresh()
        }
    }

    NavigationSuiteScaffold(
        navigationSuiteItems = {
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Dashboard,
                        contentDescription = OverviewDestination.description,
                    )
                },
                label = { Text(OverviewDestination.title) },
                selected = current == OverviewDestination,
                onClick = { backStack.select(OverviewDestination) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.FolderOpen,
                        contentDescription = DatasetsDestination.description,
                    )
                },
                label = { Text(DatasetsDestination.title) },
                selected = current == DatasetsDestination,
                onClick = { backStack.select(DatasetsDestination) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.TravelExplore,
                        contentDescription = ScraperDestination.description,
                    )
                },
                label = { Text(ScraperDestination.title) },
                selected = current == ScraperDestination,
                onClick = { backStack.select(ScraperDestination) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Tune,
                        contentDescription = PipelineDestination.description,
                    )
                },
                label = { Text(PipelineDestination.title) },
                selected = current == PipelineDestination,
                onClick = { backStack.select(PipelineDestination) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Language,
                        contentDescription = StudioDestination.description,
                    )
                },
                label = { Text(StudioDestination.title) },
                selected = current == StudioDestination,
                onClick = { backStack.select(StudioDestination) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Settings,
                        contentDescription = SettingsDestination.description,
                    )
                },
                label = { Text(SettingsDestination.title) },
                selected = current == SettingsDestination,
                onClick = { backStack.select(SettingsDestination) },
            )
        },
        navigationSuiteColors = NavigationSuiteDefaults.colors(
            navigationBarContainerColor = MaterialTheme.colorScheme.surface,
            navigationRailContainerColor = MaterialTheme.colorScheme.surface,
            navigationDrawerContainerColor = MaterialTheme.colorScheme.surface,
        ),
        containerColor = MaterialTheme.colorScheme.background,
        modifier = Modifier.fillMaxSize(),
    ) {
        NavDisplay(
            backStack = backStack,
            onBack = {
                if (backStack.size > 1) backStack.removeAt(backStack.lastIndex)
            },
            entryProvider = entryProvider {
                entry<OverviewDestination> {
                    OverviewScreen(
                        state = state,
                        runtimeStatus = runtimeStatus,
                        onRefresh = viewModel::refresh,
                        onInstallRuntime = onInstallRuntime,
                        onOpenFullStudio = {
                            backStack.select(StudioDestination)
                            if (runtimeStatus.runtimeReady && !runtimeStatus.webUiActive &&
                                !runtimeStatus.runtimeOperationPending
                            ) {
                                onStartWebUi()
                            }
                        },
                    )
                }
                entry<DatasetsDestination> {
                    DatasetsScreen(
                        runtimeStatus = runtimeStatus,
                        datasets = state.datasets,
                        loading = state.loading,
                        creating = state.creatingDataset,
                        importingDatasetId = state.importingDatasetId,
                        error = state.error,
                        onRefresh = viewModel::refresh,
                        onCreate = viewModel::createDataset,
                        onImport = viewModel::importImages,
                    )
                }
                entry<ScraperDestination> {
                    ScraperScreen(
                        state = state,
                        runtimeStatus = runtimeStatus,
                        traceFilePath = traceFilePath,
                        onInstallRuntime = onInstallRuntime,
                        onCancelOperation = onCancelOperation,
                        onStartScrape = onStartScrape,
                        onShareTrace = onShareTrace,
                    )
                }
                entry<PipelineDestination> {
                    PipelineScreen(
                        state = state,
                        runtimeStatus = runtimeStatus,
                        onInstallRuntime = onInstallRuntime,
                        onCancelOperation = onCancelOperation,
                        onRunPipeline = onRunPipeline,
                    )
                }
                entry<StudioDestination> {
                    FullStudioScreen(
                        runtimeStatus = runtimeStatus,
                        onInstallRuntime = onInstallRuntime,
                        onStartWebUi = onStartWebUi,
                        onStopWebUi = onStopWebUi,
                    )
                }
                entry<SettingsDestination> {
                    SettingsScreen(
                        state = state,
                        runtimeStatus = runtimeStatus,
                        traceFilePath = traceFilePath,
                        onRefresh = viewModel::refresh,
                        onShareTrace = onShareTrace,
                    )
                }
            },
        )
    }
}

private fun MutableList<NavKey>.select(destination: WorkspaceDestination) {
    clear()
    add(destination)
}
