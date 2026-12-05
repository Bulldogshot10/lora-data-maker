pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "LoRADataMaker"
include(":app", ":proot-engine", ":core-native")
project(":proot-engine").projectDir = file("vendor/proot-host/android/proot-engine")
