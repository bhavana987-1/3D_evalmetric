@echo off
set /p MESH_PATH="Enter the path to the 3D model (e.g., model.glb): "
set /p PROMPT="Enter the text prompt: "
set /p REF_IMAGE="Enter source image path (optional - press Enter to skip): "
set OUTPUT_DIR=results

echo.
echo ==============================================
echo Running T3Q Evaluation with:
echo Mesh: %MESH_PATH%
echo Prompt: "%PROMPT%"
if "%REF_IMAGE%"=="" (
    echo Reference Image: None
) else (
    echo Reference Image: %REF_IMAGE%
)
echo Output: %OUTPUT_DIR%
echo ==============================================
echo.

if "%REF_IMAGE%"=="" (
    python evaluate_model.py --mesh_path "%MESH_PATH%" --prompt "%PROMPT%" --output_dir "%OUTPUT_DIR%"
) else (
    python evaluate_model.py --mesh_path "%MESH_PATH%" --prompt "%PROMPT%" --ref_image_path "%REF_IMAGE%" --output_dir "%OUTPUT_DIR%"
)

pause
