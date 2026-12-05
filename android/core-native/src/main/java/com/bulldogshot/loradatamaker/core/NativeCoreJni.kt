package com.bulldogshot.loradatamaker.core

internal object NativeCoreJni {
    init {
        System.loadLibrary("ldm_core")
    }

    external fun nativeCreate(projectsRoot: String): Long
    external fun nativeDestroy(handle: Long)
    external fun nativeCapabilities(handle: Long): String
    external fun nativeListDatasets(handle: Long): String
    external fun nativeCreateDataset(handle: Long, name: String): String
    external fun nativeImportRawImages(
        handle: Long,
        datasetId: String,
        sourcePaths: Array<String>,
    ): String
}
