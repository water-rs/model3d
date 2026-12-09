# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/water-rs/model3d/releases/tag/waterui-model3d-v0.1.0) - 2026-12-09

### Added

- glTF 2.0 / GLB model viewer component on wgpu

### Fixed

- compile the Model3D doc example and scope mobile lint to device examples

### Other

- update waterui lockfile and grant actions read in ci
- add visual gallery example and upgrade to waterui main
- switch water-rs git dependencies and workflow refs from dev to main ([#11](https://github.com/water-rs/model3d/pull/11))
- release from main and retire dev ([#8](https://github.com/water-rs/model3d/pull/8))
- *(deps)* point migrated Batch 1 git dependencies to main ([#5](https://github.com/water-rs/model3d/pull/5)) ([#6](https://github.com/water-rs/model3d/pull/6))
- install the shader compilers the Windows build needs
- take GPU and input types from waterui_graphics::gpu and input
