close gcf;
load('training75K5.mat') %choose 75K5 or 75K6 for loss function Eq. (5) or Eq. (6) resp.
mesh =1; %mesh^2 is the number of generated images
progressplot(paramsGen,stGen,settings,px,mesh);
%particleswarm
function [dly,st] = Generator(dlx,params,st,px)
% fully connected
dly = fullyconnect(dlx,params.FCW1,params.FCb1);
dly = leakyrelu(dly,0.2);
% transposed convolution
dly = gpdl(reshape(dly,round(px/4),round(px/4),128,[]),'SSCB');
dly = dltranspconv(dly,params.TCW1,params.TCb1,...
    'Stride',2,'Cropping','same','DilationFactor',1);
if isempty(st.BN1)
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,...
        params.BNo1,params.BNs1,'MeanDecay',0.8);
else
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,params.BNo1,...
        params.BNs1,st.BN1.mu,st.BN1.sig,...
        'MeanDecay',.8);
end
dly = leakyrelu(dly,0.2);
dly = dltranspconv(dly,params.TCW2,params.TCb2,...
    'Stride',2,'Cropping','same');
if isempty(st.BN2)
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,...
        params.BNo2,params.BNs2,'MeanDecay',0.8);
else
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,params.BNo2,...
        params.BNs2,st.BN2.mu,st.BN2.sig,...
        'MeanDecay',.8);
end
dly = leakyrelu(dly,0.2);
dly = dlconv(dly,params.CNW1,params.CNb1,...
            'Padding','same','DilationFactor',1);
% tanh
dly = tanh(dly);
end


%% extract data
function x = gatext(x)
x = gather(extractdata(x));
end

%% gpu dl array wrapper
function dlx = gpdl(x,labels)
dlx = gpuArray(dlarray(x,labels));
end

function progressplot(paramsGen,stGen,settings,px,gr)
r = gr; c = gr;

% uncommenting following lines, input from latent space 
% can be manually introduced.
% ldvec=0.2* ...
%    [0;0;0;1;0;-1;0;1;1;0; ...
%     0;1;0;1;0;-1;0;1;1;1; ...
%     0;-1;0;1;0;-1;0;1;1;1; ...
%     0;-1;0;1;0;-1;0;1;1;1; ...
%     0;-1;0;1;0;-1;1;1;1;1; ...
%     0;-1;-1;1;0;-1;0;1;1;1; ...
%     0;-1;-1;1;0;1;0;0;1;1; ...
%     0;-1;-1;1;0;1;0;0;1;1; ...
%     0;1;0;1;0;1;0;0;1;1; ...
%     0;1;0;1;0;1;0;0;1;1];

% noise = gpdl(1*ldvec,'CB');
noise = gpdl(1*randn([settings.latentDim,r*c]),'CB');
gen_imgs = Generator(noise,paramsGen,stGen,px);
gen_imgs = reshape(gen_imgs,px,px,[]);

fig = gcf;
if ~isempty(fig.Children)
    delete(fig.Children)
end

I = imtile(gatext(gen_imgs));
I = rescale(I);
imagesc(I)
title("Generated Images")
colormap gray
colorbar
axis square

drawnow;

%save as png image
imwrite(I, 'img_0001.png');
end