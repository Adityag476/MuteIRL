plugins {
    id("com.android.application")
}

android {
    namespace = "com.muteirl.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.muteirl.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.2.0-round2"

        val includeX86_64 = (project.findProperty("includeX86_64") as String?)?.toBoolean() == true

        ndk {
            abiFilters += if (includeX86_64) listOf("arm64-v8a", "x86_64") else listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O3", "-ffast-math")
                arguments += listOf("-DANDROID_STL=c++_shared")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        viewBinding = true
        prefab = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
        }
    }

    androidResources {
        noCompress += listOf("onnx", "bin", "wav")
    }

    packaging {
        jniLibs {
            pickFirsts += listOf("**/libc++_shared.so")
            val includeX86_64 = (project.findProperty("includeX86_64") as String?)?.toBoolean() == true
            excludes += if (includeX86_64) {
                listOf("lib/x86/**", "lib/armeabi-v7a/**")
            } else {
                listOf("lib/x86/**", "lib/x86_64/**", "lib/armeabi-v7a/**")
            }
        }
    }
}

dependencies {
    implementation(files("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("com.google.oboe:oboe:1.9.3")

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")

    val cameraxVersion = "1.4.1"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    implementation("com.google.mlkit:face-detection:16.1.7")

    testImplementation("junit:junit:4.13.2")
}
