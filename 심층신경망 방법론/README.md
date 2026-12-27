<h1 align="center">심층신경망 방법론</h1>

<p align="center">딥러닝의 핵심 이론을 82개 주제로 나누어, 식을 손으로 유도하며 정리하는 노트입니다.</p>

<p align="center"><b>굵은 글씨</b>는 그중에서도 먼저 볼 핵심 주제입니다.</p>

<table>
<tr>
<td colspan="2" valign="top">
<h3>🎲 준비. 확률과 정보</h3>
<code>01</code> Bayesian inference · Gaussian · exponential family<br>
<code>02</code> Entropy · cross-entropy · KL divergence<br>
<code>03</code> Kernel · Gaussian process · Bayesian neural network · Fourier<br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>📈 A. 회귀와 분류</h3>
<code>04</code> Basis function에서 neural network로<br>
<code>05</code> Noise 분포 ↔ likelihood ↔ loss<br>
<code>06</code> Ridge · Lasso<br>
<code>07</code> Expected loss와 conditional mean<br>
<code>08</code> Bias–variance decomposition<br>
<code>09</code> Generative vs discriminative, LDA → logistic regression<br>
<code>10</code> Linear discriminant의 기하<br>
<code>11</code> Decision theory<br>
</td>
<td width="50%" valign="top">
<h3>🧠 B. 왜 깊은가, 표현 학습</h3>
<code>12</code> Curse of dimensionality<br>
<code>13</code> Manifold<br>
<code>14</code> Adaptive basis와 composition<br>
<code>15</code> Universal approximation theorem<br>
<code>16</code> No Free Lunch와 inductive bias<br>
<code>17</code> Weight-space symmetry<br>
<code>18</code> Distributed representation · transfer learning · fine-tuning<br>
<code>19</code> Contrastive learning과 InfoNCE<br>
<code>20</code> CLIP<br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>⛰️ C. 최적화</h3>
<code>21</code> Error surface와 inequivalent minima<br>
<code>22</code> Hessian과 eigendecomposition<br>
<code>23</code> Gradient descent와 condition number<br>
<code>24</code> Batch · SGD · mini-batch<br>
<code>25</code> Initialization (He · Xavier)<br>
<code>26</code> Momentum에서 Adam까지<br>
<code>27</code> Adam 이후 (AdamW 등)<br>
<code>28</code> Sharp/flat minima와 SAM<br>
<code>29</code> Batch Norm · Layer Norm<br>
</td>
<td width="50%" valign="top">
<h3>🔁 D. 역전파</h3>
<code>30</code> Backpropagation<br>
<code>31</code> Automatic differentiation<br>
<code>32</code> Softmax + cross-entropy<br>
<code>33</code> Jacobian · Hessian 계산<br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>⚖️ E. 정규화</h3>
<code>34</code> Inverse problem, invariance와 equivariance<br>
<code>35</code> Weight decay = Gaussian prior<br>
<code>36</code> Consistent regularizer와 Lq<br>
<code>37</code> Early stopping<br>
<code>38</code> Double descent<br>
<code>39</code> Parameter sharing과 semi-supervised learning<br>
<code>40</code> Residual → HC → mHC<br>
<code>41</code> Model averaging과 dropout<br>
</td>
<td width="50%" valign="top">
<h3>🖼️ F. CNN과 비전</h3>
<code>42</code> CNN의 원리<br>
<code>43</code> Saliency와 DeepDream<br>
<code>44</code> YOLO loss<br>
<code>45</code> IoU 계열과 mAP<br>
<code>46</code> Sliding window · anchor · NMS<br>
<code>47</code> Segmentation (FCN · U-Net · DeepLab)<br>
<code>48</code> Super-resolution<br>
<code>49</code> <b>Adversarial attack과 defense</b><br>
<code>50</code> Infrared image와 small target<br>
<code>51</code> Data quality 평가와 multimodal<br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>🔀 G. Transformer</h3>
<code>52</code> Token과 attention coefficient<br>
<code>53</code> <b>Query · Key · Value와 scaling</b><br>
<code>54</code> Multi-head의 표현력<br>
<code>55</code> <b>Layer 구조, Pre/Post-LN, GPT-2</b><br>
<code>56</code> Permutation equivariance · positional encoding · universal approximation<br>
<code>57</code> <b>CNN과 ViT의 inductive bias</b><br>
<code>58</code> <b>Computational complexity와 효율화</b><br>
<code>59</code> GPT: pre-training → SFT → RLHF<br>
</td>
<td width="50%" valign="top">
<h3>🕸️ H. Graph neural network</h3>
<code>60</code> <b>Adjacency matrix, permutation invariance와 equivariance</b><br>
<code>61</code> <b>Message passing (MPNN)</b><br>
<code>62</code> <b>GCN</b><br>
<code>63</code> 세 가지 classification 문제, GIN과 GGNN<br>
<code>64</code> GAT와 GATv2<br>
<code>65</code> Laplacian과 graph Fourier<br>
<code>66</code> Over-smoothing<br>
<code>67</code> <b>Fusion: concat vs Kronecker product</b><br>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<h3>🎭 I. GAN</h3>
<code>68</code> Generative model의 큰 그림<br>
<code>69</code> <b>GAN의 구조 · BCE · minimax</b><br>
<code>70</code> <b>Optimal discriminator와 JS divergence</b><br>
<code>71</code> 학습 불안정, mode collapse<br>
<code>72</code> WGAN과 WGAN-GP<br>
<code>73</code> Image GAN · CycleGAN · InfoGAN<br>
</td>
<td width="50%" valign="top">
<h3>🎨 J. VAE</h3>
<code>74</code> Autoencoder 계열<br>
<code>75</code> Latent variable과 intractable likelihood<br>
<code>76</code> <b>Jensen's inequality</b><br>
<code>77</code> <b>ELBO의 두 표현</b><br>
<code>78</code> Amortized inference와 두 gap<br>
<code>79</code> Reparameterization trick<br>
<code>80</code> <b>Gaussian KL과 최종 objective</b><br>
<code>81</code> <b>VAE 한 바퀴와 generation</b><br>
<code>82</code> Class imbalance와 prior<br>
</td>
</tr>
</table>

**참고** &nbsp;C. M. Bishop, H. Bishop, *Deep Learning: Foundations and Concepts*
