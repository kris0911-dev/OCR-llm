@echo off
rem Builds the Android app with no network, using the bundle in .\offline
rem   offline\gradle-home  Gradle user home (dependency cache + Gradle 9.2.1 distribution)
rem   offline\sdk          Android SDK subset (platform, build-tools, platform-tools)
rem   offline\jdk          JDK (Android Studio JBR)
rem Usage: build-offline.cmd [gradle tasks]   (default: assembleDebug)
setlocal
set "HERE=%~dp0"
set "BUNDLE=%HERE%offline"
if not exist "%BUNDLE%\gradle-home" (
  echo offline bundle not found at %BUNDLE%
  exit /b 1
)
set "JAVA_HOME=%BUNDLE%\jdk"
set "GRADLE_USER_HOME=%BUNDLE%\gradle-home"
set "ANDROID_HOME=%BUNDLE%\sdk"
set "ANDROID_SDK_ROOT=%BUNDLE%\sdk"
set "TASKS=%*"
if "%TASKS%"=="" set "TASKS=assembleDebug"
call "%HERE%gradlew.bat" --offline --console=plain %TASKS%
exit /b %ERRORLEVEL%
