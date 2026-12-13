%% Input image
clear; clc; close all;

rng(1);
if isfile('mnist.mat')
    load('mnist.mat','X','labels');
    assert(size(X,1)==784 && size(X,2)>=25495 && numel(labels)>=25495, 'Unexpected MNIST format');
    idx = 25495;
    x = double(reshape(X(:, idx), [28 28]).');
    if max(x(:)) > 1, x = x / max(x(:)); end
    label = labels(idx);
else
    x = zeros(28, 28);
    x(5:8, 8:21) = 1;
    x(8:24, 18:21) = 1;
    label = 7;
end
figure;
imshow(x, []);
title(['Input image, label = ', num2str(label)]);

%% Gaussian kernel
nRange = -2:2;
k = zeros(5,5);
Z = 0;
for i = 1:length(nRange)
    for j = 1:length(nRange)
        n1 = nRange(i);
        n2 = nRange(j);
        Z = Z + exp(-(n1^2 + n2^2)/2);
    end
end

for i = 1:length(nRange)
    for j = 1:length(nRange)
        n1 = nRange(i);
        n2 = nRange(j);
        k(i,j) = (1/Z)*exp(-(n1^2 + n2^2)/2);
    end
end

disp('Kernel k ='); 
disp(k);

%% Blurred image
y = conv2(x, k, 'same'); 
figure;
imshow(y, []);
title('Blurred image y = conv2(x, k, ''same'')');

%% Convolution matrix
vec_x = x(:); 

k = zeros(5, 5);
for n1 = -2:2
    for n2 = -2:2
        k(n1 + 3, n2 + 3) = exp(-(n1^2 + n2^2) / 2);
    end
end
k = k / sum(k(:)); 

Ny1 = 28 + 4; 
Ny2 = 28 + 4;
A = zeros(Ny1 * Ny2, numel(x));

for i = 1:numel(vec_x)
    basis_vector = zeros(size(x));
    basis_vector(i) = 1; 
    conv_result = conv2(basis_vector, k, 'full');
    A(:, i) = conv_result(:); 
end

vec_y = A * vec_x; 
y = reshape(vec_y, [Ny1, Ny2]); 
conv_error = norm(y - conv2(x, k, 'full'), 'fro'); 
disp(['Error: ', num2str(conv_error)]);

%% Pseudoinverse reconstruction
A_pseudo = pinv(A);
vec_y = A * vec_x; 
vec_x1 = A_pseudo * vec_y;
x1_hat = reshape(vec_x1, [28, 28]);
figure;
imshow(x1_hat, [0 1]); 
title('Reconstructed x1 using Pseudo-Inverse');
normalized_error = norm(x1_hat(:) - x(:)) / norm(x(:));
disp(['Normalized Error: ', num2str(normalized_error)]);
disp('Solution Type: MNLS (Minimum Norm Least Squares)');

%% Measurement noise
noise_sigma = 0.02; % Set to 1 for the original severe-noise experiment.
w = noise_sigma * randn(size(y)); 
y_tilde = y + w; 
figure;
subplot(1, 2, 1);
imshow(y, []);
title('Original Image y');
subplot(1, 2, 2);
imshow(y_tilde, []);
title('Noisy Image ỹ');
normalized_diff = norm(y_tilde(:) - y(:)) / norm(y(:));
disp(['Normalized Difference: ', num2str(normalized_diff)]);
%% Noisy reconstruction
A_pseudo = pinv(A);
vec_y_tilde = y_tilde(:);
vec_x2 = A_pseudo * vec_y_tilde; 
x2_hat = reshape(vec_x2, [28, 28]); 
figure;
imshow(x2_hat, [0 1]); 
title('Reconstructed x2 using Noisy Input');
normalized_error = norm(x2_hat(:) - x(:)) / norm(x(:));
disp(['Normalized Error (with noise): ', num2str(normalized_error)]);


%% Conditioning
singular_values = svd(A);
sigma_max = max(singular_values);
sigma_min = min(singular_values);
condition_number = sigma_max / sigma_min;
disp(['Condition Number of A: ', num2str(condition_number)]);
pseudo_singular_values = 1 ./ singular_values; 
disp('Singular Values of A:');
disp(singular_values');
disp('Singular Values of A_pseudo:');
disp(pseudo_singular_values');



%% Regularized reconstruction

lambdas = [0.0001, 0.001, 0.01, 0.1, 1];
errors = zeros(size(lambdas));
for i = 1:length(lambdas)
    lambda = lambdas(i);
    A_reg = (A' * A + lambda * eye(size(A, 2))) \ (A' * vec_y_tilde);
    vec_x3 = A_reg;
    x3_hat = reshape(vec_x3, [28, 28]);
    figure;
    imshow(x3_hat, [0 1]);
    title(['Reconstructed x3 with \lambda = ', num2str(lambda)]);
   
    errors(i) = norm(x3_hat(:) - x(:)) / norm(x(:));
    disp(['Normalized Error for \lambda = ', num2str(lambda), ': ', num2str(errors(i))]);
end
[~, best_index] = min(errors);
best_lambda = lambdas(best_index);
disp(['Best \lambda: ', num2str(best_lambda)]);



%% Downsampling
z = y(1:2:end, 1:2:end); 
disp(['Dimensions of z: ', num2str(size(z, 1)), 'x', num2str(size(z, 2))]);
figure;
imshow(z, []);
title('Downsampled Matrix z');

%% Reconstruction from downsampled data
vec_z = z(:);
% Select the rows of A corresponding to retained blurred pixels.
indices = reshape(1:numel(y),size(y));
indices = indices(1:2:end,1:2:end);
B = A(indices(:),:);
assert(norm(B*vec_x-vec_z) < 1e-8);
vec_x_hat4 = pinv(B) * vec_z;
x_hat4 = reshape(vec_x_hat4, size(x));
figure;
imshow(x_hat4, []);
title('Reconstructed Image from Downsampled Data (x̂4)');
norm_error4 = norm(x_hat4(:) - x(:)) / norm(x(:));
disp(['Downsampled reconstruction error: ', num2str(norm_error4)]);
