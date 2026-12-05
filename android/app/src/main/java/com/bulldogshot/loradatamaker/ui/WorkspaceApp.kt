package com.bulldogshot.loradatamaker.ui

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Dashboard
import androidx.compose.material.icons.outlined.FolderOpen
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
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.runtime.NavKey
import androidx.navigation3.ui.NavDisplay
import com.bulldogshot.loradatamaker.BackendPhase
import com.bulldogshot.loradatamaker.BackendStatus
import com.bulldogshot.loradatamaker.WorkspaceUiState
import com.bulldogshot.loradatamaker.WorkspaceViewModel

private enum class WorkspaceDestination(val title: String, val description: String) : NavKey {
    OVERVIEW("Overview", "Workspace overview"),
    DATASETS("Datasets", "Dataset library"),
    SCRAPER("Scraper", "Python image scraper"),
    PIPELINE("Pipeline", "Processing and AI engines"),
    SETTINGS("Settings", "Runtime settings and diagnostics"),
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
) {
    val backStack = remember {
        mutableStateListOf<NavKey>(WorkspaceDestination.OVERVIEW)
    }
    val current = backStack.lastOrNull() ?: WorkspaceDestination.OVERVIEW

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
                        contentDescription = WorkspaceDestination.OVERVIEW.description,
                    )
                },
                label = { Text(WorkspaceDestination.OVERVIEW.title) },
                selected = current == WorkspaceDestination.OVERVIEW,
                onClick = { backStack.select(WorkspaceDestination.OVERVIEW) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.FolderOpen,
                        contentDescription = WorkspaceDestination.DATASETS.description,
                    )
                },
                label = { Text(WorkspaceDestination.DATASETS.title) },
                selected = current == WorkspaceDestination.DATASETS,
                onClick = { backStack.select(WorkspaceDestination.DATASETS) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.TravelExplore,
                        contentDescription = WorkspaceDestination.SCRAPER.description,
                    )
                },
                label = { Text(WorkspaceDestination.SCRAPER.title) },
                selected = current == WorkspaceDestination.SCRAPER,
                onClick = { backStack.select(WorkspaceDestination.SCRAPER) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Tune,
                        contentDescription = WorkspaceDestination.PIPELINE.description,
                    )
                },
                label = { Text(WorkspaceDestination.PIPELINE.title) },
                selected = current == WorkspaceDestination.PIPELINE,
                onClick = { backStack.select(WorkspaceDestination.PIPELINE) },
            )
            item(
                icon = {
                    Icon(
                        Icons.Outlined.Settings,
                        contentDescription = WorkspaceDestination.SETTINGS.description,
                    )
                },
                label = { Text(WorkspaceDestination.SETTINGS.title) },
                selected = current == WorkspaceDestination.SETTINGS,
                onClick = { backStack.select(WorkspaceDestination.SETTINGS) },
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
            entryProvider = { key ->
                when (key) {
                    WorkspaceDestination.OVERVIEW ->
                        NavEntry(key) { OverviewScreen(state, viewModel::refresh) }
                    WorkspaceDestination.DATASETS ->
                        NavEntry(key) {
                            DatasetsScreen(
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
                    WorkspaceDestination.SCRAPER ->
                        NavEntry(key) {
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
                    WorkspaceDestination.PIPELINE ->
                        NavEntry(key) { PipelineScreen(state) }
                    WorkspaceDestination.SETTINGS ->
                        NavEntry(key) {
                            SettingsScreen(
                                state = state,
                                runtimeStatus = runtimeStatus,
                                traceFilePath = traceFilePath,
                                onRefresh = viewModel::refresh,
                                onShareTrace = onShareTrace,
                            )
                        }
                    else -> NavEntry(key) { OverviewScreen(state, viewModel::refresh) }
                }
            },
        )
    }
}

private fun MutableList<NavKey>.select(destination: WorkspaceDestination) {
    clear()
    add(destination)
}
