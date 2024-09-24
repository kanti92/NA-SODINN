
import numpy as np
import pandas as pd
import vip_hci as vip
import matplotlib.pyplot as plt
from vip_hci.config.utils_conf import pool_map, iterable
import scipy
from .utils import normality_test, mproc_compute_rescube, compute_fwhm, pca_space
import os
import imageio
import datetime
import time

class estimate_regimes:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023).

        Description
        -----------
        This class facilitates the estimation of noise regimes in NA-SODINN along a PCA-ADI post-processed frame. 
        It focuses on studying different statistics with angular separation. The statistical behavior changes when 
        there is a transition between speckle-dominated and background-dominated noise regimes. To capture this change 
        in the data, this class makes use of the two methodologies presented in Cantero et al. 2023:

        (1) Evolution analysis of statistical moments with angular separations:
        Using a rolling annulus to pave the ADI-PCA post-processed frame, which avoids the problem of small sample statistics 
        and preserves independence of samples, it computes the variance, skewness, and excess kurtosis along the different rolling 
        annuli. The presence of speckles in the data induces high variance and excess kurtosis, as well as a non-normally distributed 
        skewness behavior.

        (2) PCA p-values map:
        Detecting noise regimes can also be seen as a normality problem, since the presence of speckles induces non-gaussianity. 
        By combining different well-tested normality tests along with different arrangements of circular apertures in the rolling 
        annulus pavement, it is possible to detect speckle-dominated regimes if the global p-value is lower than a certain 
        significance threshold (alpha).

        Parameters
        ----------
        cube : numpy 3D array
            ADI image sequence. Must be pre-processed (no bad frames, no bad pixels, etc.).
        pa : list of floats
            List of parallactic angles associated with the ADI sequence.
        psf : numpy 2D array
            Instrumental Point Spread Function (PSF) associated with the ADI sequence.
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first principal component (PC), 
            the second integer the last PC, and the third integer the spacing between PCs.
        min_aper_rollann : integer
            Minimum number of independent pixels to be considered to produce the rolling annulus configurations along the FoV. Default is 100.
        alpha : float
            Significance threshold to reject the null hypothesis (data is normally distributed).
        niter : integer
            Number of different arrangements of circular apertures in each individual annulus with a rolling annulus. Default is 300.
        gif : Boolean
            If True [save parameter must be set], it will create a gif file showing the PCA-pmap evolution with the number of different 
            arrangements of circular apertures in each individual annulus with a rolling annulus (niter parameter).
        save : string
            Path to save outputs.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
    """


    def __init__(self, cube, pa, psf, pc_range,variance=0.95, nframes=12, min_aper_rollann=100, alpha=0.05, niter=150, 
                 gif=False, save=False, fwhm=False, minsep=1, nproc=1):
        
        self.cube = cube
        self.pa = pa
        self.pa_rev = np.array([-1 * x for x in self.pa])
        self.psf = psf
        if fwhm:
            self.fwhm = fwhm
        else:
            self.fwhm = compute_fwhm(self.psf)
        self.min_aper_rollann= min_aper_rollann
        self.alpha = alpha
        self.niter = niter
        self.save = save
        self.gif = gif
        self.minsep = minsep
        self.nproc = nproc
        self.variance    = variance
        self.nfr_seq     = nframes


    
        if pc_range:
            self.pclist = np.arange(pc_range[0], pc_range[1], pc_range[2])
        else:
            self.pclist = pca_space(self.cube, 
                                    round(self.minsep*self.fwhm), 
                                    round(self.cube[0].shape[0]/2)-self.fwhm, 
                                    self.variance, self.nfr_seq)
            

        newvar = np.copy(self.variance)
        while len(self.pclist)<self.nfr_seq: 
            newvar = newvar+0.002
            self.pclist = pca_space(self.cube, 
                                    round(self.minsep*self.fwhm), 
                                    round(self.cube[0].shape[0]/2)-self.fwhm, 
                                    newvar, self.nfr_seq)
            
        print('pclist = ', self.pclist)



    def resels_annulus(self, sens='clock', plot=True):

        px, py = self.xy
        cy, cx = vip.var.frame_center(self.frame)
        sep = vip.var.dist(cy, cx, float(py), float(px))

        # Initial angle and number of apertures 
        angle   = np.arcsin(self.fwhm/2./sep)*2
        nresels = int(np.floor(2*np.pi/angle))

        # Compute the coordinates of the circular apertures in the annulus
        self.resel_yy_ann = np.zeros((nresels))
        self.resel_xx_ann = np.zeros((nresels))
        cosangle = np.cos(angle)
        sinangle = np.sin(angle)
        self.resel_xx_ann[0] = px - cx
        self.resel_yy_ann[0] = py - cy
        for i in range(nresels-1):
            if sens == 'clock':
                self.resel_xx_ann[i+1] = cosangle*self.resel_xx_ann[i] + sinangle*self.resel_yy_ann[i] 
                self.resel_yy_ann[i+1] = cosangle*self.resel_yy_ann[i] - sinangle*self.resel_xx_ann[i] 
            elif sens == 'counterclock':
                self.resel_xx_ann[i+1] = cosangle*self.resel_xx_ann[i] - sinangle*self.resel_yy_ann[i] 
                self.resel_yy_ann[i+1] = cosangle*self.resel_yy_ann[i] + sinangle*self.resel_xx_ann[i]
        
        self.resel_xx_ann += cx
        self.resel_yy_ann += cy

        # Compute the value of the central pixel of each circular aperture in the annulus
        self.resel_values_ann = []
        for j in range(nresels-1):
            pixval = self.frame[round(self.resel_xx_ann[j])][round(self.resel_yy_ann[j])]
            self.resel_values_ann.append(pixval)

        if plot:
            _, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(self.frame, origin='lower', interpolation='nearest', 
                      alpha=0.5, cmap='gray')
            for i in range(self.resel_xx_ann.shape[0]):
                aper = plt.Circle((self.resel_xx_ann[i], self.resel_yy_ann[i]), radius=self.fwhm/2., 
                                  color='r',fill=False, alpha=0.8)
                ax.add_patch(aper)
                cent = plt.Circle((self.resel_xx_ann[i], self.resel_yy_ann[i]), radius=0.8, color='r', 
                                  fill=True, alpha=0.5)
                ax.add_patch(cent)
                aper_source = plt.Circle((px, py), radius=0.7, color='b', 
                                         fill=True, alpha=0.5)
                ax.add_patch(aper_source)
            ax.grid(False)
            plt.show()


    def resels_fullframe(self):

        if self.minsep is not 1:
            minsep = round(self.minsep*self.fwhm)
        else:
            minsep  = round(self.fwhm)
        maxsep  = (self.frame.shape[0]/2)-self.fwhm
        self.annulus = np.arange(minsep, maxsep, self.fwhm)

        self.list_resels=[]
        for ann in self.annulus:
            xx,yy = vip.var.get_annulus_segments(data=self.frame, inner_radius=ann, 
                                                 width=1, nsegm=1, mode='ind')[0]

            idx = np.random.choice(len(xx), 1)[0]
            self.xy = (xx[idx], yy[idx])

            self.resels_annulus(plot=False)

            self.list_resels.append(self.resel_values_ann)


    def rolling_annulus(self):

        # Compute configuration of circular apertures for each annulus in the frame FoV
        self.resels_fullframe()

        # Compute rolling annulus distribution along the frame FoV according to a minimum 
        # number of circular apertures per rolling annulus
        self.rolling_annulus_values=[]
        self.rolling_annulus_labels=[]
        self.rolling_annulus_sizes=[]
        j=0
        for i in range(len(self.annulus)):
           
            lw=i+1
            resels_rollann = []
            #print('annulus=',i+1)
            while len(resels_rollann)<self.min_aper_rollann:                
                resels_rollann = resels_rollann + self.list_resels[j]
                #print('j='+str(j)+' nresels='+str(len(resels_rollann)))

                # Si estem al ultim annulus
                if j==len(self.annulus)-1 and len(self.list_resels[j])<self.min_aper_rollann:
                    j+=1
                    break
                j+=1

            hw=j
            if lw==hw:
                if self.minsep is not 1:
                    ann_name=str(lw+self.minsep-1)
                else:
                    ann_name=str(lw)
            else:
                if self.minsep is not 1:
                    ann_name=str(lw+self.minsep-1)+'-'+str(hw+self.minsep-1)
                else:
                    ann_name=str(lw)+'-'+str(hw)
            self.rolling_annulus_labels.append(ann_name)
            j=i+1
            self.rolling_annulus_values.append(resels_rollann)
            self.rolling_annulus_sizes.append(len(resels_rollann))

        self.rolling_annulus_table = pd.DataFrame([self.rolling_annulus_labels, self.rolling_annulus_sizes], 
                                                  index=['Annulus [lambda/D].','Apertures']).transpose()
       
        

    def plot_moments(self):

        plt.figure(figsize=(25,7), facecolor='white')

        var_rescube, skew_rescube, ekur_rescube =[],[],[]
        for i in range(len(self.rescube)):
            self.frame = self.rescube[i]

            self.rolling_annulus()

            var_fr, skew_fr, ekur_fr = [],[],[]
            for rollann in self.rolling_annulus_values:
                var_fr.append(np.var(rollann))
                skew_fr.append(scipy.stats.skew(rollann))
                ekur_fr.append(scipy.stats.kurtosis(rollann, fisher=True))
            if i==0:
                pc1_var = var_fr
                pc1_skew = skew_fr
                pc1_eku = ekur_fr
            if i==len(self.rescube)-1:
                pcend_var = var_fr
                pcend_skew = skew_fr
                pcend_eku = ekur_fr
            var_rescube.append(var_fr)
            skew_rescube.append(skew_fr)
            ekur_rescube.append(ekur_fr)

            plt.subplot(1, 3, 1)
            plt.plot(var_fr, markersize=11, color='green', alpha=0.07)
            plt.xticks(ticks=np.arange(0,len(self.rolling_annulus_labels)), 
                        labels=self.rolling_annulus_labels, rotation = 45, fontsize=17)
            plt.yticks(fontsize=17)
            #plt.grid(alpha=0.4)
            
            plt.subplot(1, 3, 2)
            plt.plot(skew_fr, markersize=11, color='red', alpha=0.07)
            plt.xticks(ticks=np.arange(0,len(self.rolling_annulus_labels)), 
                        labels=self.rolling_annulus_labels, rotation = 45, fontsize=17)
            plt.yticks(fontsize=17)
            #plt.grid(alpha=0.4)
            
            plt.subplot(1, 3, 3)
            plt.plot(ekur_fr, color='blue', markersize=11, alpha=0.07)
            plt.xticks(ticks=np.arange(0,len(self.rolling_annulus_labels)), 
                        labels=self.rolling_annulus_labels, rotation = 45, fontsize=17)
            plt.yticks(fontsize=17)
            #plt.grid(alpha=0.4)

        var_rescube_avg  = np.mean(var_rescube, axis=0)
        skew_rescube_avg = np.mean(skew_rescube, axis=0)
        eku_rescube_avg  = np.mean(ekur_rescube, axis=0)

        plt.subplot(1, 3, 1)
        plt.plot(pc1_var, color='g', label='PC = '+str(self.pclist[0]), linestyle='--', marker='^', alpha=0.5, linewidth=1.5)
        plt.plot(pcend_var, color='g', label='PC = '+str(self.pclist[-1]), linestyle='--', marker='s', alpha=0.5, linewidth=1.5)
        plt.plot(var_rescube_avg, color='k', label='mean', marker='o', markersize=9, markerfacecolor='g', markeredgewidth=3, linewidth=2)
        plt.legend(fontsize=15)
        #currentAxis = plt.gca()
        #currentAxis.add_patch(Rectangle((0.03, 0), 3.8, 10000, facecolor="gray", label='IWA', zorder=200, alpha=0.2))
        plt.yscale('log')
        #plt.ylim(0,10000)
        #plt.yticks(ticks=[-1000,-100,-10,0,10])
        plt.xlim(0, len(self.rolling_annulus_labels)-1)
        plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=22)
        plt.ylabel('Variance', fontsize=22)
        plt.legend(loc=1, fontsize=17)

        plt.subplot(1, 3, 2)
        plt.plot(pc1_skew, color='r', label='PC = '+str(self.pclist[0]), linestyle='--', marker='^', alpha=0.5, linewidth=1.5)
        plt.plot(pcend_skew, color='r', label='PC = '+str(self.pclist[-1]), linestyle='--', marker='s', alpha=0.5, linewidth=1.5)
        plt.plot(skew_rescube_avg, color='k', label='mean', marker='o', markersize=9, markerfacecolor='r', markeredgewidth=3, linewidth=2)
        #currentAxis = plt.gca()
        #currentAxis.add_patch(Rectangle((0.02, -10), 3.8, 20, facecolor="gray", label='IWA', zorder=200, alpha=0.2))
        plt.yscale('symlog')
        #plt.ylim(-10,10)
        plt.xlim(0, len(self.rolling_annulus_labels)-1)
        plt.yticks(ticks=[-10,-1,0,1, 10])
        plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=22)
        plt.ylabel('Skewness', fontsize=22)
        plt.hlines(y=0.5, xmin=0, xmax=len(self.rolling_annulus_labels), color='k', linestyle=':', label='Bulmer (1979)')
        plt.hlines(y=-0.5, xmin=0, xmax=len(self.rolling_annulus_labels), color='k', linestyle=':')
        plt.legend(loc=1, fontsize=17)

        plt.subplot(1, 3, 3)
        plt.hlines(y=0, xmin=0, xmax=len(self.rolling_annulus_labels), color='k', linestyle=':', label='Mesokurtic')
        plt.plot(pc1_eku, color='b', label='PC = '+str(self.pclist[0]), linestyle='--', marker='^', alpha=0.5, linewidth=1.5)
        plt.plot(pcend_eku, color='b', label='PC ='+str(self.pclist[-1]), linestyle='--', marker='s', alpha=0.5, linewidth=1.5)
        plt.plot(eku_rescube_avg, color='k', label='mean', marker='o', markersize=9, markerfacecolor='blue', markeredgewidth=3, linewidth=2)
        #currentAxis = plt.gca()
        #currentAxis.add_patch(Rectangle((0.02, -1), 3.82, 100, facecolor="gray", label='IWA', zorder=200, alpha=0.2))
        plt.yscale('symlog')
        plt.ylim(-1,100)
        plt.xlim(0, len(self.rolling_annulus_labels)-1)
        plt.yticks(ticks=[-1,0,1,10, 100])
        plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=22)
        plt.ylabel('Excess kurtosis', fontsize=22)
        plt.legend(loc=1, fontsize=17)

        plt.tight_layout()
        if self.save:
            plt.savefig(self.save+'/moments_evolution.png', dpi=300)
            plt.close()
        else:
            plt.show()
            plt.close()


    def compute_cevr(self, cevr=0.9):

        self.cevr_curve=[]
        for roll in self.rolling_annulus_labels: 
            if '-' in roll:
                inn=int(roll.split("-")[0])
                out=int(roll.split("-")[1])
            else:
                inn=int(roll)
                out=int(roll)

            test = vip.psfsub.svd.SVDecomposer(self.cube, mode='annular', inrad=(inn*self.fwhm)-(self.fwhm/2), 
                                               outrad=(out*self.fwhm)+(self.fwhm/2), svd_mode='lapack', 
                                               scaling='temp-standard', scale_list=None, verbose=False)
            x = test.get_cevr(ncomp_list=self.pclist, plot=False, plot_save=False, plot_truncation=None)
            self.cevr_curve.append(x.loc[x.cevr>=cevr].iloc[0].ncomp)


    def compute_pcapmap(self, test_list=['sw', 'ak', 'li', 'ad'], gif=False):
        pmaps=[]
        for n in range(self.niter):
            pmap=[]
            for self.frame in self.rescube: 
                self.rolling_annulus()
                row=[]
                for ra in range(len(self.rolling_annulus_labels)): # We loop along x-axis

                    # Central pixels in a cell (pc-ra)
                    cpixels = self.rolling_annulus_values[ra]

                    random_test = np.random.choice(test_list)
                    p_value = normality_test(cpixels, test=random_test)
                    row.append(float(p_value))

                pmap.append(np.array(row))

            pmaps.append(np.array(pmap))

        self.m=[]
        for i in range(2,len(pmaps)):
            mean_map = scipy.stats.hmean(pmaps[0:i])
            self.m.append(mean_map)

        if gif and self.save:
            self.pcapmap_animation()

        self.percent = []
        for col in range(len(self.rolling_annulus_labels)):
            ra_column = [self.m[-1][i][col] for i in range(len(self.pclist))]
            result = self.percentage_stars(ra_column)
            self.percent.append(result)
        self.plot_percentage()

        self.spk_regimes, self.bck_regimes = self.threshold_check(self.percent)

        


    def plot_pcapmap(self):

        plt.figure(figsize=(11,13), dpi=100)
        #plt.title(title, fontsize=21)
        plt.imshow(self.pcapmap, cmap='viridis', vmin=0, vmax=1)
        cbar =plt.colorbar(shrink=1, aspect=50, pad=0.02)
        cbar.ax.tick_params(labelsize=15)
        cbar.set_label(label=r'$\bar{p}$', fontsize=20)
        plt.ylabel('principal component', fontsize=19)
        plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=19)
        plt.yticks(ticks=np.arange(0, len(self.pclist),2), labels=np.arange(1, self.pclist[-1]+1,2), fontsize=15, rotation = 0)
        plt.xticks(np.arange(0, len(self.pcapmap[0]),1), self.rolling_annulus_labels, rotation = 60, fontsize=15)
        plt.gca().invert_yaxis()
        plt.grid(alpha=0.2)

        # Stars rate
        x, y = (0, 0)
        for i in range(self.pcapmap.shape[0]):
            for j in range(self.pcapmap.shape[1]):
                plt.annotate(xy=(x,y), text=str(round(self.pcapmap[i][j],2)), xycoords='data', 
                            size=6, color='w', ha="center", va="center")
                if self.pcapmap[i][j]<0.05:
                    if i==0 and j==0:
                        plt.scatter(x,y-0.27,marker='*', c='yellow', label=r'$\bar{p}<\alpha$', s=15)
                    else:
                        plt.scatter(x,y-0.27,marker='*', c='yellow', s=15)
                x = x + 1
            y = y + 1
            x=0

        # CEVR line
        cevr_color='w'
        cevr_style='--'
        for cevr in range(len(self.cevr_curve)):
            if cevr==0:
                plt.hlines(y=self.cevr_curve[cevr]+0.5, xmin=-0.5+cevr, xmax=0.5+cevr, color=cevr_color, label='90% CEVR', linewidth=1, linestyle=cevr_style)
            else:
                plt.hlines(y=self.cevr_curve[cevr]+0.5, xmin=-0.5+cevr, xmax=0.5+cevr, color=cevr_color, linewidth=1, linestyle=cevr_style)
            if cevr==len(self.cevr_curve)-1:
                break
            if self.cevr_curve[cevr]==self.cevr_curve[cevr+1]:
                continue
            else:
                diff=self.cevr_curve[cevr]-self.cevr_curve[cevr+1]
                if self.cevr_curve[cevr]<self.cevr_curve[cevr+1]:
                    plt.vlines(x=0.5+cevr, ymin=-0.5+self.cevr_curve[cevr]+1, ymax=0.5+self.cevr_curve[cevr]+1, color=cevr_color, linewidth=1, linestyle=cevr_style)
                    if diff!=-1:
                        plt.vlines(x=0.5+cevr, ymin=-0.5+self.cevr_curve[cevr]+1, ymax=0.5+self.cevr_curve[cevr]-diff, color=cevr_color, linewidth=1, linestyle=cevr_style)
                        
                else:
                    plt.vlines(x=0.5+cevr, ymin=-0.5+self.cevr_curve[cevr], ymax=0.5+self.cevr_curve[cevr], color=cevr_color, linewidth=1, linestyle=cevr_style)
                    if diff!=1:
                        plt.vlines(x=0.5+cevr, ymin=-0.5+self.cevr_curve[cevr]-(diff-1), ymax=0.5+self.cevr_curve[cevr]-1, color=cevr_color, linewidth=1, linestyle=cevr_style)

        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.07), borderpad=0.8, labelcolor='w', fontsize=11,fancybox=True, shadow=False, ncol=3, 
                   facecolor='black', edgecolor='black', markerscale=1)
        plt.show()


    def pcapmap_animation(self):
        filenames = []
        for i in range(len(self.m)):
            plt.title('PCA-PMAP\nIteration='+str(i+1)+' '+ r'$\alpha$='+str(self.alpha), fontsize=10)
            plt.imshow(self.m[i], cmap='viridis', vmin = 0, vmax = 1)
            plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=9)
            plt.ylabel('Principal component', fontsize=9)
            plt.gca().invert_yaxis()
            cbar =plt.colorbar(shrink=1, aspect=50, pad=0.009)
            cbar.ax.tick_params(labelsize=9)
            cbar.set_label(label=r'$\bar{p}$', fontsize=12)
            plt.xticks(ticks= np.arange(0, len(self.rolling_annulus_labels), 1), labels=self.rolling_annulus_labels, rotation=45, fontsize=6)
            plt.yticks(ticks=np.arange(0, len(self.pclist),2), labels=np.arange(1, self.pclist[-1]+1,2), fontsize=6, rotation = 0)

            # Star indicators
            x, y = (0, 0)
            for j in range(self.m[i].shape[0]):
                for k in range(self.m[i].shape[1]):
                    if self.m[i][j][k]<=self.alpha:
                        if j==0 and k==0:
                            plt.scatter(x,y-0.27,marker='*', c='yellow', label='Speckle-dominated', s=20, edgecolor = 'k', linewidths=0.3)
                        else:
                            plt.scatter(x,y-0.27,marker='*', c='yellow', s=20, edgecolor = 'k', linewidths=0.3)
                    x = x + 1
                y = y + 1
                x=0
                    
            # create file name and append it to a list
            filename = 'm_'+str(1)+'_'+str(i+2)+'.png'
            filenames.append(filename)
            
            plt.legend(loc=2)
            plt.savefig(self.save+filename, bbox_inches='tight', dpi=200)
            plt.close()
            
        with imageio.get_writer(self.save+'/regimes.gif', mode='I') as writer:
            for filename in filenames:
                image = imageio.imread(self.save+filename)
                writer.append_data(image)
                
        # Remove files
        for filename in set(filenames):
            os.remove(self.save+filename)



    def plot_percentage(self, title=None):
        plt.figure(figsize=(8,6))
        if title:
            plt.title('m='+str(title)+' '+ r'$\alpha$='+str(self.alpha), fontsize=20)
        plt.plot(self.rolling_annulus_labels,self.percent, zorder=1, color='b', linewidth=1.5, alpha=0.5, marker='o')
        plt.ylabel('PCA-space $H_{0}$ rejection rate (%)', fontsize=21)
        plt.xlabel('Rolling annulus ($\lambda/D$)', fontsize=21)
        plt.hlines(y=50, xmin=0, xmax=len(self.rolling_annulus_labels), color='k', linestyle='--', linewidth=2, zorder=4, label='Threshold')
        plt.text(x=0.6, y=50+5, s='Speckle-dominated', zorder=5, size=12)
        plt.text(x=0.6, y=50-6, s='Background-dominated', zorder=5, size=12)
        plt.xticks(ticks= np.arange(0, len(self.rolling_annulus_labels), 1), labels=self.rolling_annulus_labels, rotation=45, fontsize=17)
        plt.yticks(fontsize=17)
        plt.ylim(0,100)
        
        plt.xlim(0,len(self.rolling_annulus_labels)-1)
        plt.legend(loc=1, fancybox=True,  fontsize=14)
        if self.save:
            plt.savefig(self.save+'/criteria.png', dpi=300)
        else:
            plt.show()
        plt.close() 


    def percentage_stars(self, vector):
        beyond_threshold = sum(1 for value in vector if value < self.alpha)
        percentage = (beyond_threshold / len(vector)) * 100
        return np.round(percentage,1)
    

    def threshold_check(self, vector):

        # indices
        above_indices = [index for index, value in enumerate(vector) if value >= 50]
        below_indices = [index for index, value in enumerate(vector) if value < 50]

        # annulus
        above_ann = [item+self.minsep for item in above_indices]
        below_ann = [item+self.minsep for item in below_indices]
        
        regimes_spk = self.detect_clusters(above_ann)
        regimes_bck = self.detect_clusters(below_ann)

        return regimes_spk, regimes_bck
    
    
    def detect_clusters(self, indices):
        clusters = []
        current_cluster = []

        for index in indices:
            if not current_cluster or index == current_cluster[-1] + 1:
                current_cluster.append(index)
            else:
                clusters.append(current_cluster)
                current_cluster = [index]

        clusters.append(current_cluster)  # Append the last cluster

        return clusters


    '''
    def merge_single_element_sublist(self, A):
        A_copy = A[:]  # Make a copy of the list
        for i in range(len(A_copy)):
            if len(A_copy[i]) == 1:  # If sublist has only one element
                value = A_copy[i][0]
                min_diff = float('inf')
                closest_index = None

                # Find closest sublist
                for j in range(len(A_copy)):
                    if j != i:
                        for num in A_copy[j]:
                            diff = abs(num - value)
                            if diff < min_diff:
                                min_diff = diff
                                closest_index = j
                
                # Append value to closest sublist
                A[closest_index].append(value)
                A[closest_index].sort()
                
                # Remove the sublist with only one element
                del A[i]

        return A  # Exit after fixing one sublist
    '''
    

    def merge_single_element_sublist(self, speckle, background):

        spk_check = any(len(sublist) == 0 for sublist in speckle)
        bck_check = any(len(sublist) == 0 for sublist in background)

        if spk_check==True:
            speckle=[]
        if bck_check==True:
            background=[]

        merged_list = speckle + background
        merged_flat = [item for sublist in merged_list for item in sublist]
        C = sorted(merged_flat)

        todelete=[]
        for i in range(len(merged_list)):
            if len(merged_list[i])==1:
                ann=merged_list[i][0]

                # Extract annulus 
                filtered = [j for j in C if j != ann]

                # Calculate absolute differences
                differences = [abs(x - ann) for x in filtered]

                # Find the closest number to C
                closest = filtered[differences.index(min(differences))]

                for sublist in merged_list:
                    if closest in sublist:
                        sublist.append(ann)
                        break
                
                todelete.append(i)

            else:
                pass

        todelete.sort(reverse=True)
        for index in todelete:
            del merged_list[index]

        merged_list = [sorted(sublist) for sublist in merged_list]

        return merged_list


            

    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        print(19*'--')
        print('\033[1mRegimes estimator\033[0m running')
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

        self.rescube = pool_map(self.nproc, mproc_compute_rescube,self.cube, self.pa_rev, 
                                self.fwhm, iterable(self.pclist))
        
        self.plot_moments()
        self.compute_pcapmap(gif=self.gif)
        self.rolling_annulus_labels

        print('Speckle regimes (\u03BB/D)    = ', self.spk_regimes)
        print('Background regimes (\u03BB/D) = ', str(self.bck_regimes)+'\n')

        self.regimes = self.merge_single_element_sublist(self.spk_regimes, self.bck_regimes)
        self.regimes = sorted(self.regimes, key=lambda x: x[0])
        print('Regimes for generating: ', self.regimes)

        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        print('Total execution time: '+str(proc_time)+' min.\n')






        
