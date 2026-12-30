<h1 align="center">심층신경망 방법론</h1>

<p align="center">딥러닝의 핵심 이론을 82개 주제로 나누고, 수식을 직접 유도하며 정리하는 노트입니다.<br>번호 순서대로 읽으면 앞 주제에서 남은 문제가 다음 주제로 이어집니다.</p>

<p align="center"><b>굵은 글씨</b>는 단원별 핵심 주제입니다.</p>

<table>
<tr>
<td width="43%" valign="top">
<h3>🎲 준비. 확률과 정보</h3>
<p>딥러닝의 학습은 loss를 최소화하는 과정입니다. 먼저 그 loss가 어떻게 정해지는지 다룹니다.</p>
<p>확률분포를 가정하고 maximum likelihood를 적용하면 squared error와 cross-entropy가 유도됩니다. 이 학습은 data의 분포와 model의 분포 사이의 KL divergence를 줄이는 것과 같습니다. 여기에 prior를 더하면 Bayesian inference가 됩니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>01</code> <b>Gaussian · exponential family</b><br>
<code>02</code> <b>Entropy · cross-entropy · KL divergence</b><br>
<code>03</code> Bayesian inference · Bayesian neural network · kernel · Gaussian process<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>📈 A. Regression과 classification</h3>
<p>Loss를 최소화하면 어떤 예측을 얻는지, 가장 단순한 linear model에서 확인합니다.</p>
<p>Squared error의 최적 예측은 conditional mean이고, 실제 model의 error는 bias, variance, noise로 분해됩니다. Ridge와 lasso는 bias를 조금 늘리는 대신 variance를 줄입니다. Classification에서는 decision boundary와 decision theory까지 다룹니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>04</code> Noise 분포 ↔ likelihood ↔ loss<br>
<code>05</code> Expected loss와 conditional mean<br>
<code>06</code> <b>Bias–variance decomposition</b><br>
<code>07</code> Ridge · Lasso와 shrinkage<br>
<code>08</code> Generative vs discriminative, LDA → logistic regression<br>
<code>09</code> Linear discriminant의 기하학적 해석<br>
<code>10</code> Decision theory<br>
<code>11</code> Basis function에서 neural network로<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🧠 B. Representation learning</h3>
<p>Linear model은 basis function을 미리 정해 두어야 하는데, 입력 차원이 커지면 필요한 basis function의 수가 급격히 늘어납니다.</p>
<p>실제 data는 대개 낮은 차원의 manifold 근처에 모여 있습니다. Deep network는 그곳에 맞는 basis function을 data로 학습해 이 문제를 완화하고, 이렇게 학습한 representation은 다른 task에도 활용할 수 있습니다. Label 대신 data의 짝을 이용하는 contrastive learning과 CLIP도 다룹니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>12</code> Curse of dimensionality<br>
<code>13</code> Manifold<br>
<code>14</code> <b>Adaptive basis와 composition</b><br>
<code>15</code> Distributed representation · transfer learning · fine-tuning<br>
<code>16</code> Contrastive learning과 InfoNCE<br>
<code>17</code> CLIP<br>
<code>18</code> Universal approximation theorem<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🔁 C. Backpropagation</h3>
<p>Universal approximation theorem은 좋은 weight가 존재한다는 것만 보장합니다. 실제로 찾으려면 모든 weight에 대한 gradient가 필요합니다.</p>
<p>Backpropagation은 출력의 error를 chain rule에 따라 역방향으로 전파해, 한 번의 backward pass로 gradient를 모두 계산합니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>19</code> <b>Softmax + cross-entropy</b><br>
<code>20</code> <b>Backpropagation</b><br>
<code>21</code> Automatic differentiation<br>
<code>22</code> Jacobian · Hessian 계산<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>⛰️ D. Optimization</h3>
<p>Gradient만으로는 학습이 안정적으로 진행되지 않습니다. Learning rate는 loss의 curvature에 의해 제한되고, network가 깊어지면 vanishing/exploding gradient가 발생합니다.</p>
<p>Hessian으로 수렴 조건을 분석한 뒤 momentum과 Adam, initialization, normalization, residual connection을 차례로 다룹니다. 마지막의 flat minima는 다음 단원의 generalization으로 이어집니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>23</code> Weight-space symmetry<br>
<code>24</code> Error surface와 inequivalent minima<br>
<code>25</code> Hessian과 eigendecomposition<br>
<code>26</code> <b>Gradient descent와 condition number</b><br>
<code>27</code> Batch · SGD · mini-batch<br>
<code>28</code> Momentum에서 Adam까지<br>
<code>29</code> Adam 이후 (AdamW 등)<br>
<code>30</code> Initialization (He · Xavier)<br>
<code>31</code> Batch Norm · Layer Norm<br>
<code>32</code> Residual → HC → mHC<br>
<code>33</code> Sharp/flat minima와 SAM<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>⚖️ E. Regularization</h3>
<p>Training loss가 낮다고 해서 generalization이 보장되지는 않습니다. 같은 training data를 설명하는 solution이 여러 개 존재하기 때문입니다.</p>
<p>Regularization은 inductive bias를 더해 가능한 solution의 범위를 좁히는 방법입니다. 대표적인 예인 weight decay는 준비에서 다룬 Gaussian prior에 해당합니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>34</code> No Free Lunch와 inductive bias<br>
<code>35</code> Inverse problem, invariance와 equivariance<br>
<code>36</code> <b>Weight decay = Gaussian prior</b><br>
<code>37</code> Consistent regularizer와 Lq<br>
<code>38</code> Early stopping<br>
<code>39</code> Model averaging과 dropout<br>
<code>40</code> Double descent<br>
<code>41</code> Parameter sharing과 semi-supervised learning<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🖼️ F. CNN과 vision</h3>
<p>Inductive bias는 loss뿐 아니라 network의 구조에도 넣을 수 있습니다.</p>
<p>CNN은 image의 locality와 translation equivariance를 convolution으로 구현한 구조입니다. 이를 바탕으로 adversarial attack, detection, segmentation, super-resolution을 다룹니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>42</code> <b>CNN의 원리</b><br>
<code>43</code> Saliency와 DeepDream<br>
<code>44</code> <b>Adversarial attack과 defense</b><br>
<code>45</code> Sliding window · anchor · NMS<br>
<code>46</code> YOLO loss<br>
<code>47</code> IoU 계열과 mAP<br>
<code>48</code> Segmentation (FCN · U-Net · DeepLab)<br>
<code>49</code> Infrared image와 small target<br>
<code>50</code> Super-resolution<br>
<code>51</code> Data quality 평가와 multimodal<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🔀 G. Transformer</h3>
<p>Convolution은 receptive field가 제한적이고, 입력과 관계없이 같은 weight를 사용합니다.</p>
<p>Self-attention은 입력에서 계산한 weight로 모든 token을 직접 연결합니다. 대신 위치 정보를 따로 넣어야 하고, 계산량이 token 수의 제곱에 비례합니다. 마지막에는 이 구조로 GPT를 학습하는 과정을 다룹니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>52</code> Kernel regression에서 attention coefficient로<br>
<code>53</code> <b>Query · Key · Value와 scaling</b><br>
<code>54</code> Multi-head의 표현력<br>
<code>55</code> <b>Layer 구조, Pre/Post-LN, GPT-2</b><br>
<code>56</code> Permutation equivariance · positional encoding · universal approximation<br>
<code>57</code> <b>CNN과 ViT의 inductive bias</b><br>
<code>58</code> <b>Computational complexity와 효율화</b><br>
<code>59</code> GPT: pre-training → SFT → RLHF<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🕸️ H. Graph neural network</h3>
<p>분자나 social network처럼 연결 관계가 주어진 data에서는 모든 node 쌍의 attention을 계산할 필요가 없습니다.</p>
<p>GNN은 연결된 이웃끼리만 message를 주고받으며, node의 순서에 영향을 받지 않도록 설계합니다. Layer를 많이 쌓으면 node끼리 비슷해지는 over-smoothing이 생기므로, 부족한 정보는 다른 data와의 fusion으로 보완합니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>60</code> <b>Adjacency matrix, permutation invariance와 equivariance</b><br>
<code>61</code> <b>Message passing (MPNN)</b><br>
<code>62</code> <b>GCN</b><br>
<code>63</code> GAT와 GATv2<br>
<code>64</code> Node · edge · graph classification, GIN과 GGNN<br>
<code>65</code> Fourier · graph Laplacian · graph Fourier<br>
<code>66</code> Over-smoothing<br>
<code>67</code> <b>Fusion: concat vs Kronecker product</b><br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🎭 I. GAN</h3>
<p>지금까지의 model은 주로 입력이 주어졌을 때의 출력을 학습했습니다. 새로운 data를 생성하려면 data의 분포 자체를 학습해야 하지만, image 같은 고차원 분포는 식으로 나타내기 어렵습니다.</p>
<p>GAN은 분포를 명시적으로 정의하지 않고, discriminator를 속이도록 generator를 학습시킵니다. Discriminator가 최적이면 이 학습은 JS divergence를 줄이는 것과 같습니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>68</code> Generative model 개요와 change of variables<br>
<code>69</code> <b>GAN의 구조 · BCE · minimax</b><br>
<code>70</code> <b>Optimal discriminator와 JS divergence</b><br>
<code>71</code> 학습 불안정과 mode collapse<br>
<code>72</code> WGAN과 WGAN-GP<br>
<code>73</code> Image GAN · CycleGAN · InfoGAN<br>
</td>
</tr>
<tr>
<td width="43%" valign="top">
<h3>🎨 J. VAE</h3>
<p>GAN은 학습이 불안정하고 likelihood를 계산할 수 없습니다.</p>
<p>VAE는 다시 maximum likelihood에서 출발합니다. 다만 likelihood를 직접 계산할 수 없으므로, 그 lower bound인 ELBO를 최대화합니다. Posterior는 encoder로 근사하고, reparameterization trick으로 encoder까지 gradient를 전달합니다.</p>
</td>
<td width="57%" valign="top">
<br>
<code>74</code> Autoencoder 계열<br>
<code>75</code> Latent variable: GMM에서 intractable likelihood까지<br>
<code>76</code> <b>Jensen's inequality</b><br>
<code>77</code> <b>ELBO의 두 표현과 EM algorithm</b><br>
<code>78</code> <b>Amortized inference와 inference gap</b><br>
<code>79</code> <b>Reparameterization trick</b><br>
<code>80</code> <b>Gaussian KL과 최종 objective</b><br>
<code>81</code> <b>VAE의 전체 학습 과정과 generation</b><br>
<code>82</code> Class imbalance와 prior<br>
</td>
</tr>
</table>

**참고** &nbsp;기호는 Bishop 교재를 따릅니다.<br>
C. M. Bishop, H. Bishop, *Deep Learning: Foundations and Concepts* · K. P. Murphy, *Probabilistic Machine Learning: An Introduction*
