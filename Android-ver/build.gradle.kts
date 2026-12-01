buildscript {
  // AGP 8.7.3 asks for Kotlin stdlib/reflect 1.9.23, which the Nexus maven-offline repo
  // does not have. Use 1.9.20 (same minor release, which the Nexus has) for Gradle's own
  // build classpath.
  val kotlinLibs = setOf(
    "kotlin-stdlib", "kotlin-stdlib-jdk7", "kotlin-stdlib-jdk8", "kotlin-stdlib-common", "kotlin-reflect",
  )
  configurations.classpath {
    resolutionStrategy.eachDependency {
      if (requested.group == "org.jetbrains.kotlin" && requested.name in kotlinLibs) {
        useVersion("1.9.20")
        because("1.9.23 is not in the Nexus maven-offline repo")
      }
    }
  }
}

plugins {
  alias(libs.plugins.android.application) apply false
}
