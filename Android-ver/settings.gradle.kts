// Offline / corporate builds: point Gradle at a Nexus (or Artifactory) group repository that
// proxies Google, Maven Central and the Gradle plugin portal. Set in gradle.properties,
// ~/.gradle/gradle.properties or with -P / ORG_GRADLE_PROJECT_* environment variables:
//   nexusUrl=https://nexus.example.com/repository/maven-public/
//   nexusUser=...  nexusPassword=...   (optional)
pluginManagement {
  val nexusUrl = providers.gradleProperty("nexusUrl").orNull?.takeIf { it.isNotBlank() }
  val nexusUser = providers.gradleProperty("nexusUser").orNull
  val nexusPassword = providers.gradleProperty("nexusPassword").orNull
  repositories {
    if (nexusUrl != null) {
      maven {
        url = uri(nexusUrl)
        isAllowInsecureProtocol = nexusUrl.startsWith("http://")
        if (nexusUser != null) {
          credentials {
            username = nexusUser
            password = nexusPassword
          }
        }
      }
      return@repositories
    }
    google {
      content {
        includeGroupByRegex("com\\.android.*")
        includeGroupByRegex("com\\.google.*")
        includeGroupByRegex("androidx.*")
      }
    }
    mavenCentral()
    gradlePluginPortal()
  }
}

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  val nexusUrl = providers.gradleProperty("nexusUrl").orNull?.takeIf { it.isNotBlank() }
  val nexusUser = providers.gradleProperty("nexusUser").orNull
  val nexusPassword = providers.gradleProperty("nexusPassword").orNull
  repositories {
    if (nexusUrl != null) {
      maven {
        url = uri(nexusUrl)
        isAllowInsecureProtocol = nexusUrl.startsWith("http://")
        if (nexusUser != null) {
          credentials {
            username = nexusUser
            password = nexusPassword
          }
        }
      }
      return@repositories
    }
    google()
    mavenCentral()
  }
}

rootProject.name = "PP-OCRv6 Scanner"

include(":app")
