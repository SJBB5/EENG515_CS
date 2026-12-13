function kspace = load_mri_data(file_idx, slice_idx, multicoil, dataset)
% load_mri_data  Load a k-space slice from the fastMRI dataset.
%                Data source: https://fastmri.med.nyu.edu/
%
%   kspace = load_mri_data(file_idx, slice_idx, multicoil, dataset)
%
%   file_idx  - which .h5 scan to load (default: 1)
%   slice_idx - which slice to extract (default: middle slice)
%   multicoil - true to return all coils (default: false)
%   dataset   - 'knee' or 'brain' subfolder filter (default: 'knee')
%
%   Returns:
%     kspace  - single-coil: (width x height)
%               multi-coil:  (width x height x num_coils)

if nargin < 1, file_idx = 1; end
if nargin < 3, multicoil = false; end
if nargin < 4, dataset = 'knee'; end

raw_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'raw', dataset);

% Extract tar if not yet done
tar_files = dir(fullfile(raw_dir, '*.tar'));
if isempty(tar_files), tar_files = dir(fullfile(raw_dir, '**', '*.tar')); end
if ~isempty(tar_files) && isempty(dir(fullfile(raw_dir, '**', '*.h5')))
    tar_path = fullfile(tar_files(1).folder, tar_files(1).name);
    fprintf('Extracting %s...\n', tar_files(1).name);
    try
        untar(tar_path, raw_dir);
    catch
        [status, msg] = system(sprintf('tar -xf "%s" -C "%s"', tar_path, raw_dir));
        if status ~= 0
            error('Extraction failed: %s', msg);
        end
    end
end

% Locate .h5 files
h5_files = dir(fullfile(raw_dir, '**', '*.h5'));
if isempty(h5_files)
    error('No .h5 files found in %s. Check that the tar extracted correctly.', raw_dir);
end

h5_path = fullfile(h5_files(file_idx).folder, h5_files(file_idx).name);
fprintf('Loading: %s\n', h5_files(file_idx).name);

% Read k-space
% fastMRI stores kspace as complex64. Python shape: (slices, coils, height, width).
% MATLAB h5read reverses dims:                      (width, height, coils, slices).
% For single-coil knee: (368, 640, 1, num_slices).
raw = h5read(h5_path, '/kspace');

% Handle complex layout for older MATLAB versions
if isstruct(raw)
    kspace_all = complex(raw.r, raw.i);
else
    kspace_all = raw;
end
kspace_all = double(kspace_all);          % single -> double for accurate FFT checks

% Dimension handling:
%   single-coil file: (width, height, slices)          -> 3D
%   multi-coil file:  (width, height, coils, slices)   -> 4D
is_multicoil_file = ndims(kspace_all) == 4;

if is_multicoil_file
    num_slices = size(kspace_all, 4);
    num_coils  = size(kspace_all, 3);
else
    num_slices = size(kspace_all, 3);
    num_coils  = 1;
    kspace_all = reshape(kspace_all, size(kspace_all,1), size(kspace_all,2), 1, num_slices);
end
% kspace_all is now always (width, height, coils, slices)

if nargin < 2 || isempty(slice_idx)
    slice_idx = round(num_slices / 2);
end

kspace = squeeze(kspace_all(:, :, :, slice_idx));   % (width, height, coils)

if ~multicoil
    kspace = kspace(:, :, 1);  % (width, height)
end

fprintf('k-space ready: %dx%d  coils: %d  (slice %d/%d)\n', ...
    size(kspace,1), size(kspace,2), num_coils, slice_idx, num_slices);
