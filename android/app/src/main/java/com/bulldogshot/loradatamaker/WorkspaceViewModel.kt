package com.bulldogshot.loradatamaker

import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.bulldogshot.loradatamaker.core.CoreCapabilities
import com.bulldogshot.loradatamaker.core.DatasetSummary
import com.bulldogshot.loradatamaker.core.NativeCoreRepository
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class WorkspaceUiState(
    val loading: Boolean = true,
    val creatingDataset: Boolean = false,
    val importingDatasetId: String? = null,
    val capabilities: CoreCapabilities? = null,
    val datasets: List<DatasetSummary> = emptyList(),
    val error: String? = null,
    val message: String = "Initializing native workspace…",
)

class WorkspaceViewModel(
    private val repository: NativeCoreRepository,
) : ViewModel() {
    private val mutableState = MutableStateFlow(WorkspaceUiState())
    val uiState: StateFlow<WorkspaceUiState> = mutableState.asStateFlow()

    init {
        refresh()
    }

    fun refresh() {
        viewModelScope.launch {
            mutableState.update {
                it.copy(loading = true, error = null, message = "Loading native workspace…")
            }
            runCatching {
                val capabilities = repository.initialize()
                val datasets = repository.listDatasets()
                capabilities to datasets
            }.onSuccess { (capabilities, datasets) ->
                mutableState.update {
                    it.copy(
                        loading = false,
                        capabilities = capabilities,
                        datasets = datasets,
                        message = "Native workspace is ready.",
                        error = null,
                    )
                }
            }.onFailure { error ->
                mutableState.update {
                    it.copy(
                        loading = false,
                        message = "Native core initialization failed.",
                        error = error.message ?: error.javaClass.simpleName,
                    )
                }
            }
        }
    }

    fun createDataset(name: String) {
        if (mutableState.value.creatingDataset) return
        viewModelScope.launch {
            mutableState.update { it.copy(creatingDataset = true, error = null) }
            runCatching { repository.createDataset(name) }
                .onSuccess { created ->
                    mutableState.update {
                        it.copy(
                            creatingDataset = false,
                            datasets = listOf(created) + it.datasets,
                            message = "Dataset created.",
                        )
                    }
                }
                .onFailure { error ->
                    mutableState.update {
                        it.copy(
                            creatingDataset = false,
                            error = error.message ?: "Dataset creation failed.",
                        )
                    }
                }
        }
    }

    fun importImages(datasetId: String, uris: List<Uri>) {
        if (mutableState.value.importingDatasetId != null || uris.isEmpty()) return
        viewModelScope.launch {
            mutableState.update {
                it.copy(
                    importingDatasetId = datasetId,
                    error = null,
                    message = "Importing images with the native Dataset Manager…",
                )
            }
            try {
                val result = repository.importRawImages(datasetId, uris)
                val refreshed = try {
                    repository.listDatasets()
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (error: Exception) {
                    mutableState.update {
                        it.copy(
                            importingDatasetId = null,
                            message = "Images imported; dataset list refresh failed.",
                            error = "Import succeeded (" + result.imported +
                                " imported, " + result.skipped + " skipped), but refreshing the dataset list failed: " +
                                (error.message ?: error.javaClass.simpleName),
                        )
                    }
                    return@launch
                }

                mutableState.update {
                    it.copy(
                        importingDatasetId = null,
                        datasets = refreshed,
                        message = "Imported " + result.imported + " images; skipped " +
                            result.skipped + ".",
                        error = null,
                    )
                }
            } catch (cancelled: CancellationException) {
                mutableState.update {
                    it.copy(
                        importingDatasetId = null,
                        message = "Image import cancelled.",
                    )
                }
                throw cancelled
            } catch (error: Exception) {
                mutableState.update {
                    it.copy(
                        importingDatasetId = null,
                        error = error.message ?: "Image import failed.",
                    )
                }
            }
        }
    }
}
