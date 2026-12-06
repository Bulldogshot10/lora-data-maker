package com.bulldogshot.loradatamaker.ui

import android.app.DownloadManager
import android.net.Uri
import android.os.Environment
import android.webkit.CookieManager
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.CloudDownload
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material.icons.outlined.Terminal
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import kotlinx.coroutines.delay
import java.net.URI
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.bulldogshot.loradatamaker.BackendPhase
import com.bulldogshot.loradatamaker.BackendStatus
import com.bulldogshot.loradatamaker.WorkspaceUiState
import com.bulldogshot.loradatamaker.core.DatasetSummary

internal fun isAllowedStudioOrigin(rawUrl: String): Boolean {
    val uri = runCatching { URI(rawUrl) }.getOrNull() ?: return false
    return uri.scheme.equals("http", ignoreCase = true) &&
        uri.host == "127.0.0.1" &&
        uri.port == 8787 &&
        uri.userInfo == null
}

@Composable
fun OverviewScreen(
    state: WorkspaceUiState,
    runtimeStatus: BackendStatus,
    onRefresh: () -> Unit,
    onInstallRuntime: () -> Unit,
    onOpenFullStudio: () -> Unit,
) {
    val installing = runtimeStatus.phase == BackendPhase.Installing
    val installEnabled = runtimeStatus.phase !in setOf(
        BackendPhase.Installing,
        BackendPhase.Starting,
        BackendPhase.Running,
        BackendPhase.Scraping,
        BackendPhase.Stopping,
    ) && !runtimeStatus.webUiActive && !runtimeStatus.runtimeOperationPending

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 22.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("WORKSPACE", color = MaterialTheme.colorScheme.primary, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                Text("Dataset studio", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.SemiBold)
                Text("Native image-data preparation", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            IconButton(onClick = onRefresh) {
                Icon(Icons.Outlined.Refresh, contentDescription = "Refresh workspace")
            }
        }

        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(24.dp),
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Outlined.Memory, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.size(9.dp))
                    Text("NATIVE CORE", style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    StatusPill(if (state.capabilities != null) "ONLINE" else "INITIALIZING", state.capabilities != null)
                }
                Text(
                    "C++ owns private dataset indexing and image import. The full preparation pipeline and browser automation run in the isolated Debian PRoot workspace.",
                    style = MaterialTheme.typography.bodyLarge,
                )
                if (state.loading) {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                } else {
                    Text(state.message, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                }
                state.error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
            }
        }

        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(24.dp),
            color = MaterialTheme.colorScheme.surfaceContainer,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("RUNTIME SETUP", style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold)
                Text(
                    "Provision the app-private Debian environment and the complete processing stack in one step.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodySmall,
                )
                Button(
                    onClick = onInstallRuntime,
                    enabled = installEnabled,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    if (installing) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(18.dp),
                            strokeWidth = 2.dp,
                        )
                        Spacer(Modifier.size(9.dp))
                        Text("Installing Core Engines…")
                    } else {
                        Icon(Icons.Outlined.CloudDownload, contentDescription = null)
                        Spacer(Modifier.size(9.dp))
                        Text("Install All Core Engines")
                    }
                }
                OutlinedButton(
                    onClick = onOpenFullStudio,
                    enabled = !runtimeStatus.runtimeOperationPending,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Outlined.Language, contentDescription = null)
                    Spacer(Modifier.size(9.dp))
                    Text("Open Full Studio · Main Features")
                }
                Text(
                    runtimeStatus.message,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        Text("AT A GLANCE", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            MetricCard(
                modifier = Modifier.weight(1f),
                label = "Datasets",
                value = state.datasets.size.toString(),
                icon = { Icon(Icons.Outlined.Folder, contentDescription = null) },
            )
            MetricCard(
                modifier = Modifier.weight(1f),
                label = "Raw images",
                value = state.datasets.sumOf { it.rawCount }.toString(),
                icon = { Icon(Icons.Outlined.Image, contentDescription = null) },
            )
        }

        Text("ENGINE STATUS", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            EngineStatusRow(
                "Dataset manager",
                "Native filesystem and project metadata",
                state.capabilities?.datasetManager == "ready",
            )
            EngineStatusRow(
                "PRoot processing stack",
                "OpenCV, libvips, and image-quality dependencies in Debian",
                runtimeStatus.engineReady,
            )
            EngineStatusRow(
                "AI runtime stack",
                "ONNX Runtime, llama.cpp, and local VLM support in Debian",
                runtimeStatus.engineReady,
            )
        }
        Text(
            "PROCESSING AND AI RUNTIMES WILL ONLY SHOW READY AFTER THEY ARE LINKED AND TESTED.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.labelSmall,
        )
    }
}

@Composable
fun DatasetsScreen(
    runtimeStatus: BackendStatus,
    datasets: List<DatasetSummary>,
    loading: Boolean,
    creating: Boolean,
    importingDatasetId: String?,
    error: String?,
    onRefresh: () -> Unit,
    onCreate: (String) -> Unit,
    onImport: (String, List<Uri>) -> Unit,
) {
    var showCreate by rememberSaveable { mutableStateOf(false) }
    var name by rememberSaveable { mutableStateOf("") }
    var requestedDatasetId by rememberSaveable { mutableStateOf<String?>(null) }
    val runtimeBusy = runtimeStatus.runtimeOperationPending ||
        runtimeStatus.webUiActive ||
        runtimeStatus.phase in setOf(
            BackendPhase.Installing,
            BackendPhase.Starting,
            BackendPhase.Running,
            BackendPhase.Scraping,
            BackendPhase.Stopping,
        )
    val datasetMutationsEnabled = !runtimeBusy &&
        importingDatasetId == null &&
        !creating
    val picker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { selected ->
        val datasetId = requestedDatasetId
        requestedDatasetId = null
        if (datasetId != null && selected.isNotEmpty() && datasetMutationsEnabled) {
            onImport(datasetId, selected)
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 22.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("LIBRARY", color = MaterialTheme.colorScheme.primary, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                Text("Datasets", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.SemiBold)
                Text(datasets.size.toString() + " projects in private storage", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            IconButton(onClick = onRefresh) {
                Icon(Icons.Outlined.Refresh, contentDescription = "Refresh datasets")
            }
            Button(
                onClick = { name = ""; showCreate = true },
                enabled = datasetMutationsEnabled,
            ) {
                Icon(Icons.Outlined.Add, contentDescription = null)
                Spacer(Modifier.size(6.dp))
                Text("New")
            }
        }

        if (error != null) Text(error, color = MaterialTheme.colorScheme.error)
        if (runtimeBusy) {
            InfoPanel(
                "Dataset edits paused",
                "Stop the active scraper, pipeline, or Full Studio session before creating or importing images.",
            )
        }
        if (loading) LinearProgressIndicator(Modifier.fillMaxWidth())

        if (datasets.isEmpty() && !loading) {
            EmptyState(
                icon = { Icon(Icons.Outlined.Folder, contentDescription = null) },
                title = "No datasets yet",
                description = "Create a project to start collecting training images.",
            )
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(datasets, key = { it.id }) { dataset ->
                    DatasetCard(
                        dataset = dataset,
                        importing = importingDatasetId == dataset.id,
                        mutationEnabled = datasetMutationsEnabled,
                        onImport = {
                            requestedDatasetId = dataset.id
                            picker.launch(arrayOf("image/*"))
                        },
                    )
                }
            }
        }
    }

    if (showCreate) {
        AlertDialog(
            onDismissRequest = { if (!creating) showCreate = false },
            title = { Text("Create dataset") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = name,
                        onValueChange = { name = it },
                        label = { Text("Dataset name") },
                        placeholder = { Text("portrait-study") },
                        singleLine = true,
                        keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Text(
                        "A private project will be created for raw images, processed files, and exports.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        onCreate(name.trim())
                        showCreate = false
                    },
                    enabled = name.isNotBlank() && datasetMutationsEnabled,
                ) {
                    if (creating) CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                    else Text("Create")
                }
            },
            dismissButton = {
                TextButton(onClick = { showCreate = false }, enabled = !creating) { Text("Cancel") }
            },
        )
    }
}

@Composable
fun ScraperScreen(
    state: WorkspaceUiState,
    runtimeStatus: BackendStatus,
    traceFilePath: String?,
    onInstallRuntime: () -> Unit,
    onCancelOperation: () -> Unit,
    onStartScrape: (String, String, String, Int) -> Unit,
    onShareTrace: () -> Unit,
) {
    val installing = runtimeStatus.phase == BackendPhase.Installing
    val scraping = runtimeStatus.phase == BackendPhase.Scraping
    val ready = runtimeStatus.runtimeReady

    var selectedDatasetId by rememberSaveable { mutableStateOf("") }
    var query by rememberSaveable { mutableStateOf("") }
    var targetText by rememberSaveable { mutableStateOf("100") }
    var backend by rememberSaveable { mutableStateOf("playwright-google") }
    var datasetMenu by rememberSaveable { mutableStateOf(false) }
    var backendMenu by rememberSaveable { mutableStateOf(false) }

    LaunchedEffect(state.datasets) {
        if (state.datasets.isNotEmpty() &&
            state.datasets.none { it.id == selectedDatasetId }
        ) {
            selectedDatasetId = state.datasets.first().id
        }
    }

    val selectedDataset = state.datasets.firstOrNull { it.id == selectedDatasetId }
    val browserRequired = backend in setOf(
        "chromium",
        "playwright-bing",
        "playwright-google",
        "playwright-site",
    )
    val target = targetText.toIntOrNull()
    val runtimeBusy = runtimeStatus.runtimeOperationPending ||
        runtimeStatus.webUiActive ||
        runtimeStatus.phase in setOf(
            BackendPhase.Installing,
            BackendPhase.Starting,
            BackendPhase.Running,
            BackendPhase.Scraping,
            BackendPhase.Stopping,
        )
    val canStart = ready && !runtimeBusy && !installing && !scraping &&
        selectedDataset != null && query.isNotBlank() &&
        target != null && target in 1..2000 &&
        (!browserRequired || runtimeStatus.browserReady)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 22.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(15.dp),
    ) {
        PageTitle(
            "SCRAPER",
            "Python browser worker",
            "Python finds and downloads candidates. Native C++ owns project storage and image import.",
        )

        EnginePanel(
            icon = { Icon(Icons.Outlined.CloudDownload, contentDescription = null) },
            title = "Debian PRoot runtime",
            subtitle = runtimeStatus.message,
            status = when {
                installing -> "INSTALLING"
                scraping -> "SCRAPING"
                runtimeStatus.runtimeOperationPending -> "FINISHING"
                ready -> "READY"
                runtimeStatus.phase == BackendPhase.Failed -> "FAILED"
                else -> "NOT INSTALLED"
            },
            positive = ready,
        )

        when {
            installing -> {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                OutlinedButton(onClick = onCancelOperation, modifier = Modifier.fillMaxWidth()) {
                    Text("Cancel installation")
                }
            }
            scraping -> {
                val progress = if (runtimeStatus.scrapeTarget > 0) {
                    (runtimeStatus.scrapeDownloaded.toFloat() / runtimeStatus.scrapeTarget).coerceIn(0f, 1f)
                } else 0f
                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier.fillMaxWidth(),
                )
                Text(
                    runtimeStatus.scrapeDownloaded.toString() + " / " +
                        runtimeStatus.scrapeTarget + " images",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
                OutlinedButton(onClick = onCancelOperation, modifier = Modifier.fillMaxWidth()) {
                    Text("Cancel scrape")
                }
            }
            runtimeStatus.runtimeOperationPending -> {
                InfoPanel(
                    "Finishing previous operation",
                    "The PRoot child process is still shutting down. New scraping and installation actions stay disabled until it exits.",
                )
            }
            !ready -> {
                Button(onClick = onInstallRuntime, enabled = !runtimeBusy, modifier = Modifier.fillMaxWidth()) {
                    Text(if (runtimeStatus.phase == BackendPhase.Failed) "Retry full setup" else "Install All · PRoot + Core Engines")
                }
            }
            else -> {
                InfoPanel(
                    title = "Runtime status",
                    body = if (runtimeStatus.browserReady) {
                        "Debian, Python, Playwright, and Chromium passed the install smoke test."
                    } else {
                        "Debian and Python are ready. Browser backends require a successful Chromium setup."
                    },
                )

                if (!runtimeStatus.browserReady) {
                    OutlinedButton(onClick = onInstallRuntime, enabled = !runtimeBusy, modifier = Modifier.fillMaxWidth()) {
                        Text("Retry Chromium / Playwright setup")
                    }
                }

                Text("NEW SCRAPE JOB", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                Text("Dataset", style = MaterialTheme.typography.labelLarge)
                Box {
                    OutlinedButton(
                        onClick = { datasetMenu = true },
                        enabled = state.datasets.isNotEmpty(),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(selectedDataset?.name ?: "Select a dataset")
                    }
                    DropdownMenu(expanded = datasetMenu, onDismissRequest = { datasetMenu = false }) {
                        state.datasets.forEach { dataset ->
                            DropdownMenuItem(
                                text = { Text(dataset.name) },
                                onClick = {
                                    selectedDatasetId = dataset.id
                                    datasetMenu = false
                                },
                            )
                        }
                    }
                }
                if (state.datasets.isEmpty()) {
                    Text(
                        "Create a dataset in the Datasets tab before scraping.",
                        color = MaterialTheme.colorScheme.error,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }

                Text("Search backend", style = MaterialTheme.typography.labelLarge)
                Box {
                    OutlinedButton(
                        onClick = { backendMenu = true },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(backend)
                    }
                    DropdownMenu(expanded = backendMenu, onDismissRequest = { backendMenu = false }) {
                        listOf(
                            "playwright-google",
                            "playwright-bing",
                            "playwright-site",
                            "chromium",
                            "duckduckgo",
                            "google",
                            "direct",
                        ).forEach { option ->
                            DropdownMenuItem(
                                text = { Text(option) },
                                onClick = {
                                    backend = option
                                    backendMenu = false
                                },
                            )
                        }
                    }
                }

                OutlinedTextField(
                    value = query,
                    onValueChange = { query = it },
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text(if (backend == "playwright-site") "Page URL" else "Search query") },
                    placeholder = {
                        Text(if (backend == "playwright-site") "https://example.com/gallery" else "portrait photography")
                    },
                    singleLine = true,
                )
                OutlinedTextField(
                    value = targetText,
                    onValueChange = { targetText = it.filter(Char::isDigit).take(4) },
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("Image target") },
                    supportingText = { Text("1–2000 images") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                )
                Button(
                    onClick = {
                        val amount = target ?: return@Button
                        onStartScrape(selectedDatasetId, query.trim(), backend, amount)
                    },
                    enabled = canStart,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Start scraping")
                }
            }
        }

        runtimeStatus.error?.let {
            InfoPanel("Last error", it)
        }

        if (runtimeStatus.logs.isNotEmpty()) {
            Text(
                if (scraping) "WORKER OUTPUT" else "INSTALL OUTPUT",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold,
            )
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.surfaceVariant,
            ) {
                Text(
                    runtimeStatus.logs.takeLast(18).joinToString("\n"),
                    modifier = Modifier.padding(12.dp),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        if (traceFilePath != null) {
            OutlinedButton(onClick = onShareTrace, modifier = Modifier.fillMaxWidth()) {
                Text("Share installer trace")
            }
            Text(
                traceFilePath.substringAfterLast('/'),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
fun PipelineScreen(
    state: WorkspaceUiState,
    runtimeStatus: BackendStatus,
    onInstallRuntime: () -> Unit,
    onCancelOperation: () -> Unit,
    onRunPipeline: (String, String, List<String>) -> Unit,
) {
    val capabilities = state.capabilities
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 22.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(15.dp),
    ) {
        PageTitle(
            "PIPELINE",
            "Processing and AI",
            "Native engine adapters are independently linked and reported by the C++ core.",
        )
        EnginePanel(
            icon = { Icon(Icons.Outlined.Image, contentDescription = null) },
            title = "OpenCV · Debian engine",
            subtitle = "Image transforms, detection, and quality filters",
            status = if (runtimeStatus.engineReady) "READY" else "NOT INSTALLED",
            positive = runtimeStatus.engineReady,
        )
        EnginePanel(
            icon = { Icon(Icons.Outlined.Storage, contentDescription = null) },
            title = "libvips · Debian engine",
            subtitle = "Memory-efficient high-throughput image processing",
            status = if (runtimeStatus.engineReady) "READY" else "NOT INSTALLED",
            positive = runtimeStatus.engineReady,
        )
        EnginePanel(
            icon = { Icon(Icons.Outlined.Memory, contentDescription = null) },
            title = "ONNX Runtime · Debian engine",
            subtitle = "WD14 / JoyTag model inference",
            status = if (runtimeStatus.engineReady) "READY" else "NOT INSTALLED",
            positive = runtimeStatus.engineReady,
        )
        EnginePanel(
            icon = { Icon(Icons.Outlined.AutoAwesome, contentDescription = null) },
            title = "llama.cpp · Debian engine",
            subtitle = "Local GGUF vision-language captioning runtime",
            status = if (runtimeStatus.engineReady) "READY" else "NOT INSTALLED",
            positive = runtimeStatus.engineReady,
        )
        InfoPanel(
            "PRoot engine environment",
            if (runtimeStatus.engineReady) {
                "OpenCV, libvips, ONNX Runtime, and llama.cpp are installed in the private Debian rootfs. Model weights are downloaded separately when a tagger or local VLM preset is first used."
            } else {
                "Install All provisions Debian, Python, Chromium, OpenCV, libvips, ONNX Runtime, and llama.cpp inside the app-private PRoot environment."
            },
        )
        if (runtimeStatus.phase == BackendPhase.Installing) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text(runtimeStatus.message, color = MaterialTheme.colorScheme.onSurfaceVariant)
            OutlinedButton(onClick = onCancelOperation, modifier = Modifier.fillMaxWidth()) {
                Text("Cancel installation")
            }
        } else if (!runtimeStatus.engineReady || !runtimeStatus.runtimeReady) {
            Button(
                onClick = onInstallRuntime,
                enabled = !runtimeStatus.runtimeOperationPending,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(if (runtimeStatus.phase == BackendPhase.Failed) "Retry Install All" else "Install All Core Engines")
            }
        }
        runtimeStatus.logs.takeLast(20).takeIf { it.isNotEmpty() }?.let { lines ->
            InfoPanel("Engine installer output", lines.joinToString("\\n"))
        }

        var selectedDatasetId by rememberSaveable { mutableStateOf("") }
        LaunchedEffect(state.datasets) {
            if (state.datasets.isNotEmpty() && state.datasets.none { it.id == selectedDatasetId }) {
                selectedDatasetId = state.datasets.first().id
            }
        }
        val selectedDataset = state.datasets.firstOrNull { it.id == selectedDatasetId }
        var datasetMenuExpanded by rememberSaveable { mutableStateOf(false) }
        val busy = !runtimeStatus.runtimeReady ||
            runtimeStatus.runtimeOperationPending ||
            runtimeStatus.webUiActive ||
            runtimeStatus.phase in setOf(
            BackendPhase.Installing, BackendPhase.Starting, BackendPhase.Running,
            BackendPhase.Scraping, BackendPhase.Stopping,
        )

        Text("DATASET PIPELINE", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        if (selectedDataset == null) {
            InfoPanel("No dataset selected", "Create a dataset or import images in the Datasets tab before running processing stages.")
        } else {
            Box {
                OutlinedButton(
                    onClick = { datasetMenuExpanded = true },
                    modifier = Modifier.fillMaxWidth(),
                    enabled = state.datasets.isNotEmpty() && !busy,
                ) {
                    Text("Project: ${selectedDataset.name}")
                }
                DropdownMenu(
                    expanded = datasetMenuExpanded,
                    onDismissRequest = { datasetMenuExpanded = false },
                ) {
                    state.datasets.forEach { dataset ->
                        DropdownMenuItem(
                            text = { Text(dataset.name) },
                            onClick = {
                                selectedDatasetId = dataset.id
                                datasetMenuExpanded = false
                            },
                        )
                    }
                }
            }
            Button(
                onClick = {
                    onRunPipeline(
                        selectedDataset.id,
                        selectedDataset.name,
                        listOf("build", "--from-stage", "validate", "--to-stage", "pack"),
                    )
                },
                enabled = !busy && runtimeStatus.engineReady,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Prepare Dataset · Validate → ZIP")
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("validate")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Validate") }
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("clean")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Clean / Dedup") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("process")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Process") }
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("tag")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Tag") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("clean-tags")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Clean Tags") }
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("caption")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Caption") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("export")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("Kohya Export") }
                OutlinedButton(
                    onClick = { onRunPipeline(selectedDataset.id, selectedDataset.name, listOf("pack")) },
                    enabled = !busy && runtimeStatus.engineReady,
                    modifier = Modifier.weight(1f),
                ) { Text("ZIP Pack") }
            }
        }
        if (runtimeStatus.phase in setOf(BackendPhase.Starting, BackendPhase.Running)) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text(runtimeStatus.message, color = MaterialTheme.colorScheme.onSurfaceVariant)
            OutlinedButton(onClick = onCancelOperation, modifier = Modifier.fillMaxWidth()) {
                Text("Cancel pipeline")
            }
        }
    }
}

@Composable
fun FullStudioScreen(
    runtimeStatus: BackendStatus,
    onInstallRuntime: () -> Unit,
    onStartWebUi: () -> Unit,
    onStopWebUi: () -> Unit,
) {
    var webView by remember { mutableStateOf<WebView?>(null) }
    var pendingFileCallback by remember {
        mutableStateOf<ValueCallback<Array<Uri>>?>(null)
    }
    val filePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { selected ->
        val callback = pendingFileCallback
        pendingFileCallback = null
        callback?.onReceiveValue(selected.takeIf { it.isNotEmpty() }?.toTypedArray())
    }
    var pageLoaded by rememberSaveable { mutableStateOf(false) }

    LaunchedEffect(runtimeStatus.webUiActive) {
        pageLoaded = false
        if (runtimeStatus.webUiActive) {
            repeat(12) {
                if (pageLoaded) return@LaunchedEffect
                delay(1000)
                if (!pageLoaded) webView?.reload()
            }
        } else {
            webView?.stopLoading()
        }
    }
    DisposableEffect(Unit) {
        onDispose {
            pendingFileCallback?.onReceiveValue(null)
            pendingFileCallback = null
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        PageTitle(
            "FULL STUDIO",
            "Complete dataset workspace",
            "The main-branch WebUI runs locally inside the app through the private Debian PRoot environment.",
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            if (!runtimeStatus.webUiActive) {
                Button(
                    onClick = onStartWebUi,
                    enabled = runtimeStatus.runtimeReady && !runtimeStatus.runtimeOperationPending,
                    modifier = Modifier.weight(1f),
                ) { Text("Launch Full Studio") }
            } else {
                OutlinedButton(
                    onClick = { webView?.reload(); pageLoaded = false },
                    modifier = Modifier.weight(1f),
                ) { Text("Reload") }
                OutlinedButton(
                    onClick = onStopWebUi,
                    modifier = Modifier.weight(1f),
                ) { Text("Stop Studio") }
            }
        }

        if (!runtimeStatus.runtimeReady) {
            InfoPanel(
                "Runtime not installed",
                "Install All provisions Debian PRoot, Python, Chromium/Playwright, OpenCV, libvips, ONNX Runtime, llama.cpp, and WireGuard proxy support.",
            )
            if (runtimeStatus.phase == BackendPhase.Installing) {
                LinearProgressIndicator(Modifier.fillMaxWidth())
            }
            Text(
                runtimeStatus.message,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                style = MaterialTheme.typography.bodySmall,
            )
            Button(
                onClick = onInstallRuntime,
                enabled = runtimeStatus.phase != BackendPhase.Installing &&
                    !runtimeStatus.runtimeOperationPending,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    if (runtimeStatus.phase == BackendPhase.Installing) {
                        "Installing Core Engines…"
                    } else {
                        "Install All Core Engines"
                    },
                )
            }
            runtimeStatus.error?.let { InfoPanel("Installer error", it) }
        } else if (runtimeStatus.webUiActive) {
            Text(
                if (pageLoaded) "LOCAL SERVER · CONNECTED" else "LOCAL SERVER · CONNECTING",
                color = MaterialTheme.colorScheme.primary,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
            )
            AndroidView(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                factory = { context ->
                    WebView(context).apply {
                        settings.javaScriptEnabled = true
                        settings.domStorageEnabled = true
                        settings.allowFileAccess = false
                        // Android's Storage Access Framework returns content:// URIs.
                        // Keep filesystem URL access disabled; enable only picker-backed content URIs.
                        settings.allowContentAccess = true
                        settings.javaScriptCanOpenWindowsAutomatically = false
                        settings.setSupportMultipleWindows(false)
                        webChromeClient = object : WebChromeClient() {
                            override fun onShowFileChooser(
                                view: WebView,
                                filePathCallback: ValueCallback<Array<Uri>>,
                                fileChooserParams: FileChooserParams,
                            ): Boolean {
                                pendingFileCallback?.onReceiveValue(null)
                                pendingFileCallback = filePathCallback
                                filePicker.launch(arrayOf("*/*"))
                                return true
                            }
                        }
                        setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
                            if (!isAllowedStudioOrigin(url)) {
                                android.widget.Toast.makeText(
                                    context,
                                    "Blocked download outside the local Full Studio server.",
                                    android.widget.Toast.LENGTH_LONG,
                                ).show()
                                return@setDownloadListener
                            }
                            runCatching {
                                val request = DownloadManager.Request(Uri.parse(url))
                                    .setTitle(URLUtil.guessFileName(url, contentDisposition, mimeType))
                                    .setDescription("Downloading dataset archive")
                                    .setNotificationVisibility(
                                        DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED,
                                    )
                                    .setDestinationInExternalPublicDir(
                                        Environment.DIRECTORY_DOWNLOADS,
                                        URLUtil.guessFileName(url, contentDisposition, mimeType),
                                    )
                                if (!mimeType.isNullOrBlank()) request.setMimeType(mimeType)
                                if (!userAgent.isNullOrBlank()) request.addRequestHeader("User-Agent", userAgent)
                                CookieManager.getInstance().getCookie(url)
                                    ?.takeIf { it.isNotBlank() }
                                    ?.let { request.addRequestHeader("Cookie", it) }
                                context.getSystemService(DownloadManager::class.java).enqueue(request)
                            }.onFailure {
                                android.widget.Toast.makeText(
                                    context,
                                    "Download failed: ${it.message ?: "unknown error"}",
                                    android.widget.Toast.LENGTH_LONG,
                                ).show()
                            }
                        }
                        webViewClient = object : WebViewClient() {
                            override fun shouldOverrideUrlLoading(
                                view: WebView,
                                request: WebResourceRequest,
                            ): Boolean {
                                return !isAllowedStudioOrigin(request.url.toString())
                            }

                            override fun onPageFinished(view: WebView, url: String) {
                                pageLoaded = isAllowedStudioOrigin(url)
                            }
                        }
                        webView = this
                        loadUrl("http://127.0.0.1:8787")
                    }
                },
                update = { view ->
                    if (view.url.isNullOrBlank()) view.loadUrl("http://127.0.0.1:8787")
                },
                onRelease = { released ->
                    released.stopLoading()
                    pendingFileCallback?.onReceiveValue(null)
                    pendingFileCallback = null
                    if (webView === released) webView = null
                    released.destroy()
                },
            )
        } else if (runtimeStatus.runtimeOperationPending) {
            InfoPanel(
                "Finishing previous operation",
                "The PRoot child process is still shutting down. Full Studio will be available when it exits.",
            )
        } else {
            InfoPanel(
                "Full Studio is stopped",
                "Launch the complete main-branch workspace for project management, gallery curation, advanced scraping and date filters, SafeSearch, WireGuard, WD14/JoyTag presets, deterministic and VLM captions, quality filters, face crop, Kohya export, and ZIP downloads.",
            )
            runtimeStatus.error?.let { InfoPanel("Runtime error", it) }
        }
    }
}

@Composable
fun SettingsScreen(
    state: WorkspaceUiState,
    runtimeStatus: BackendStatus,
    traceFilePath: String?,
    onRefresh: () -> Unit,
    onShareTrace: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 22.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(15.dp),
    ) {
        PageTitle("PREFERENCES", "Settings", "Application runtime, diagnostics, and private storage.")
        EnginePanel(
            icon = { Icon(Icons.Outlined.Memory, contentDescription = null) },
            title = "Native C++ core",
            subtitle = state.capabilities?.core ?: "Initializing",
            status = if (state.capabilities != null) "ONLINE" else "OFFLINE",
            positive = state.capabilities != null,
        )
        EnginePanel(
            icon = { Icon(Icons.Outlined.Terminal, contentDescription = null) },
            title = "Debian PRoot",
            subtitle = "Full dataset pipeline, browser automation, and runtime dependencies in private Debian PRoot.",
            status = if (runtimeStatus.runtimeReady) "READY" else "NOT INSTALLED",
            positive = runtimeStatus.runtimeReady,
        )
        InfoPanel(
            "Private storage",
            "Debian and dataset files live inside the app sandbox. Uninstalling or clearing app data removes the private environment and datasets.",
        )
        if (traceFilePath != null) {
            InfoPanel(
                "Installer diagnostics",
                "JSONL trace includes PRoot command stages, exact exit codes, elapsed time, PTY output, and exception stack traces.",
            )
            OutlinedButton(onClick = onShareTrace, modifier = Modifier.fillMaxWidth()) {
                Text("Share latest installer trace")
            }
            Text(
                traceFilePath,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        OutlinedButton(onClick = onRefresh) { Text("Refresh native engine status") }
    }
}

@Composable
private fun PageTitle(eyebrow: String, title: String, subtitle: String) {
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        Text(eyebrow, color = MaterialTheme.colorScheme.primary, fontSize = 11.sp, fontWeight = FontWeight.Bold)
        Text(title, style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.SemiBold)
        Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun MetricCard(
    modifier: Modifier,
    label: String,
    value: String,
    icon: @Composable () -> Unit,
) {
    ElevatedCard(
        modifier = modifier,
        colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
        shape = RoundedCornerShape(20.dp),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            icon()
            Text(value, style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.SemiBold)
            Text(label, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun EngineStatusRow(title: String, description: String, ready: Boolean) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Icon(
            Icons.Outlined.CheckCircle,
            contentDescription = null,
            tint = if (ready) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline,
        )
        Spacer(Modifier.size(10.dp))
        Column(Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.Medium)
            Text(description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        StatusPill(if (ready) "READY" else "PENDING", ready)
    }
}

@Composable
private fun EnginePanel(
    icon: @Composable () -> Unit,
    title: String,
    subtitle: String,
    status: String,
    positive: Boolean,
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(42.dp), contentAlignment = Alignment.Center) { icon() }
            Spacer(Modifier.size(12.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(title, fontWeight = FontWeight.SemiBold)
                Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            StatusPill(status, positive)
        }
    }
}

@Composable
private fun StatusPill(label: String, positive: Boolean) {
    Surface(
        shape = RoundedCornerShape(100.dp),
        color = if (positive) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Text(
            label,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            color = if (positive) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun InfoPanel(title: String, body: String) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, fontWeight = FontWeight.SemiBold)
            Text(body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun DatasetCard(
    dataset: DatasetSummary,
    importing: Boolean,
    mutationEnabled: Boolean,
    onImport: () -> Unit,
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
        shape = RoundedCornerShape(18.dp),
    ) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Surface(
                modifier = Modifier.size(44.dp),
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.primaryContainer,
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(Icons.Outlined.Folder, contentDescription = null, tint = MaterialTheme.colorScheme.onPrimaryContainer)
                }
            }
            Spacer(Modifier.size(12.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(dataset.name, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    dataset.rawCount.toString() + " raw images · " + dataset.id.take(8),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            OutlinedButton(onClick = onImport, enabled = mutationEnabled && !importing) {
                if (importing) CircularProgressIndicator(Modifier.size(15.dp), strokeWidth = 2.dp)
                else Text("Add images")
            }
        }
    }
}

@Composable
private fun EmptyState(
    icon: @Composable () -> Unit,
    title: String,
    description: String,
) {
    Column(
        modifier = Modifier.fillMaxWidth().padding(vertical = 50.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        icon()
        Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
        Text(description, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
