plugins {
    `java-library`
    `maven-publish`
}

group = "tech.kayys.tafkir"
version = "0.1.0-SNAPSHOT"

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

repositories {
    mavenCentral()
    mavenLocal()
}

dependencies {
    api(project(":data:core:tafkir-learn-sampling"))
    // GradTensor is currently exposed by public Dataset.Sample and DataLoader tensor APIs.
    // Keep this as api until those tensor contracts move to a dedicated integration artifact.
    api(project(":ml:tafkir-ml-autograd"))
    implementation("tech.kayys.aljabr:aljabr-spi-model:0.1.0-SNAPSHOT")
    //implementation(project(":spi:aljabr-spi-multimodal"))
    implementation("tech.kayys.aljabr:aljabr-spi-tokenizer:0.1.0-SNAPSHOT")
    implementation("com.fasterxml.jackson.core:jackson-databind")
    testImplementation(group = "org.junit.jupiter", name = "junit-jupiter")
    testRuntimeOnly(group = "org.junit.platform", name = "junit-platform-launcher", version = "1.10.2")
}

publishing {
    publications {
        create<MavenPublication>("mavenJava") {
            from(components["java"])
        }
    }
    repositories {
        mavenLocal()
    }
}

tasks.jar {
    manifest {
        attributes(
            mapOf(
                "Automatic-Module-Name" to "tech.kayys.tafkir.ml.data"
            )
        )
    }
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}
