plugins {
    `java-library`
    `maven-publish`
}

group = "tech.kayys.tafkir"
version = "0.3.0-SNAPSHOT"

dependencies {
    // Public integration contracts: tensor values and Tafkir's generic trainer API.
    api("tech.kayys.aljabr:aljabr-tensor:0.1.0-SNAPSHOT")
    api(project(":training:api:tafkir-trainer-api"))

    // Tests use the CPU provider explicitly; consumers choose their own backend.
    testImplementation("tech.kayys.aljabr:aljabr-backend-cpu:0.1.0-SNAPSHOT")
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

tasks.withType<JavaCompile> {
    options.compilerArgs.add("--enable-preview")
    options.compilerArgs.add("--add-modules=jdk.incubator.vector")
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}

publishing {
    publications {
        create<MavenPublication>("maven") {
            from(components["java"])
            groupId = "tech.kayys.tafkir"
            artifactId = "tafkir-ml-aljabr"
            version = "0.3.0-SNAPSHOT"
        }
    }
}
