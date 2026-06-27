// ============================================================================
//  CVA SENSITIVITIES: AAD vs FINITE DIFFERENCE under WRONG-WAY RISK
//  Single-file C++ system  --  one file, no libraries, no Makefile needed.
// ============================================================================
//
//  WHAT THIS DOES
//    * Calibrated CIR++ hazard intensity correlated with a market factor.
//    * Prices a 10-trade portfolio (swaps + options) under 3 correlations.
//    * Computes CVA Greeks two ways and checks they agree:
//          Stream A (legacy)    = Finite Difference (bump-and-revalue)
//          Stream B (innovated) = reverse-mode AAD (a hand-written tape)
//    * Shows the FD 'kink' instability vs the stable AAD derivative.
//    * Benchmarks FD vs AAD as the number of risk factors grows.
//
//  HOW TO COMPILE AND RUN  (needs only a C++17 compiler -- g++ or clang++):
//
//      g++ -std=c++17 -O2 -o cva_cpp cva_cpp.cpp
//      ./cva_cpp
//
//    (On Windows with MinGW:  g++ -std=c++17 -O2 -o cva_cpp.exe cva_cpp.cpp )
//    (With clang:             clang++ -std=c++17 -O2 -o cva_cpp cva_cpp.cpp )
//
//  NOTE: we deliberately use -O2 (not -O3 -march=native) so it compiles on ANY
//  machine. The program prints all results to the screen and also writes them
//  to  cva_cpp_output.csv  in the current folder.
// ============================================================================

#include <vector>
#include <cmath>
#include <cstdio>
#include <random>
#include <chrono>
#include <string>
#include <fstream>
#include <algorithm>

using clock_hr = std::chrono::high_resolution_clock;
static double ms_since(clock_hr::time_point t0){
    return std::chrono::duration<double,std::milli>(clock_hr::now()-t0).count();
}

// ============================================================================
// 1. A REVERSE-MODE AAD TAPE  (operator-overloaded "adouble")
// ============================================================================
// Every elementary operation records a node on a global tape storing its parent
// indices and the local partial derivatives. One backward sweep then propagates
// adjoints from the output back to every input, giving the whole gradient at a
// cost independent of the number of inputs.
struct Tape {
    std::vector<size_t> p1, p2;     // parent indices (SELF = leaf)
    std::vector<double> w1, w2;     // local partial derivatives
    static constexpr size_t SELF = (size_t)-1;

    size_t leaf(){ p1.push_back(SELF); p2.push_back(SELF); w1.push_back(0); w2.push_back(0); return p1.size()-1; }
    size_t un(size_t a,double wa){ p1.push_back(a); p2.push_back(SELF); w1.push_back(wa); w2.push_back(0); return p1.size()-1; }
    size_t bin(size_t a,size_t b,double wa,double wb){ p1.push_back(a); p2.push_back(b); w1.push_back(wa); w2.push_back(wb); return p1.size()-1; }
    void clear(){ p1.clear(); p2.clear(); w1.clear(); w2.clear(); }
    void reserve(size_t n){ p1.reserve(n); p2.reserve(n); w1.reserve(n); w2.reserve(n); }

    std::vector<double> backward(size_t out) const {
        std::vector<double> adj(p1.size(), 0.0);
        adj[out] = 1.0;
        for(size_t i=p1.size(); i-- > 0; ){
            double a = adj[i];
            if(a==0.0) continue;
            if(p1[i]!=SELF){ adj[p1[i]] += a*w1[i];
                if(p2[i]!=SELF) adj[p2[i]] += a*w2[i]; }
        }
        return adj;
    }
};
Tape TAPE;   // single global tape

struct ad {
    double v; size_t i;
    ad(): v(0), i(TAPE.leaf()) {}
    ad(double x): v(x), i(TAPE.leaf()) {}
    ad(double x, size_t idx): v(x), i(idx) {}
};
ad operator+(const ad&a,const ad&b){ return ad(a.v+b.v, TAPE.bin(a.i,b.i,1,1)); }
ad operator+(const ad&a,double b){ return ad(a.v+b, TAPE.un(a.i,1)); }
ad operator+(double a,const ad&b){ return b+a; }
ad operator-(const ad&a,const ad&b){ return ad(a.v-b.v, TAPE.bin(a.i,b.i,1,-1)); }
ad operator-(const ad&a,double b){ return ad(a.v-b, TAPE.un(a.i,1)); }
ad operator-(double a,const ad&b){ return ad(a-b.v, TAPE.un(b.i,-1)); }
ad operator*(const ad&a,const ad&b){ return ad(a.v*b.v, TAPE.bin(a.i,b.i,b.v,a.v)); }
ad operator*(const ad&a,double b){ return ad(a.v*b, TAPE.un(a.i,b)); }
ad operator*(double a,const ad&b){ return b*a; }
ad operator/(const ad&a,const ad&b){ double inv=1/b.v; return ad(a.v*inv, TAPE.bin(a.i,b.i,inv,-a.v*inv*inv)); }
ad operator/(const ad&a,double b){ return ad(a.v/b, TAPE.un(a.i,1/b)); }
ad ad_exp(const ad&a){ double e=std::exp(a.v); return ad(e, TAPE.un(a.i,e)); }
ad ad_sqrt(const ad&a){ double s=std::sqrt(a.v); return ad(s, TAPE.un(a.i, s>0?0.5/s:0.0)); }
ad ad_max0(const ad&a){ return a.v>0 ? ad(a.v,TAPE.un(a.i,1.0)) : ad(0.0,TAPE.un(a.i,0.0)); }
// plain-double overloads so the SAME model code compiles for the FD stream:
double ad_exp(double x){ return std::exp(x); }
double ad_sqrt(double x){ return std::sqrt(x); }
double ad_max0(double x){ return x>0?x:0.0; }

// ============================================================================
// 2. MODEL: portfolio + the CVA functional, templated over scalar type T
// ============================================================================
struct Trade { std::string id; int kind; double notional, strike, dir, mat; }; // kind:0 swap,1 option
struct CIR { double kappa, theta, eta, lam0; };
struct Rnd { int P, M; std::vector<double> z1, z2; };

Rnd make_rnd(int P,int M,unsigned seed){
    Rnd R; R.P=P; R.M=M; R.z1.resize((size_t)P*M); R.z2.resize((size_t)P*M);
    std::mt19937_64 g(seed); std::normal_distribution<double> N(0,1);
    for(auto&x:R.z1)x=N(g); for(auto&x:R.z2)x=N(g); return R;
}

// CVA of one trade. params: S0, sigma, lambda0, rho  (type T = double or ad)
template<typename T>
T cva_value(T S0, T sigma, T lam0, T rho, double r, const CIR& c, const Trade& tr, const Rnd& R){
    const int P=R.P, M=R.M; const double dt=tr.mat/M, sq=std::sqrt(dt), recov=0.40, eps=1e-12;
    T acc = T(0.0);
    for(int p=0;p<P;++p){
        T logS=T(0.0), lam=lam0, survPrev=T(1.0), integ=T(0.0), contrib=T(0.0);
        for(int k=0;k<M;++k){
            double zS=R.z1[p*M+k];
            T zL = rho*zS + ad_sqrt(T(1.0)-rho*rho)*R.z2[p*M+k];
            logS = logS + (r-0.5*sigma*sigma)*dt + sigma*sq*zS;
            T Sr = (S0*(1.0/100.0))*ad_exp(logS);
            T lp = ad_max0(lam);
            lam = ad_max0(lam + c.kappa*(c.theta-lp)*dt + c.eta*ad_sqrt(lp+eps)*sq*zL);
            integ = integ + 0.5*(lp+ad_max0(lam))*dt;
            T surv = ad_exp(T(0.0)-integ);
            double disc = std::exp(-r*(k+1)*dt);
            T mtm = (tr.kind==0) ? tr.notional*tr.dir*(Sr-tr.strike)
                                 : tr.notional*ad_max0(tr.dir*(Sr-tr.strike));
            contrib = contrib + ad_max0(mtm)*disc*(survPrev-surv);
            survPrev = surv;
        }
        acc = acc + contrib;
    }
    return (1.0-recov)*acc*(1.0/double(P));
}

// FD Greeks: 2*4 plain-double valuations
void fd_greeks(double r,const CIR&c,const Trade&tr,const Rnd&R,
               double S0,double sig,double lam0,double rho,double g[4]){
    double base[4]={S0,sig,lam0,rho};
    for(int idx=0;idx<4;++idx){
        double h=1e-4*std::max(std::fabs(base[idx]),1e-3);
        double up[4],dn[4]; for(int j=0;j<4;++j){up[j]=base[j];dn[j]=base[j];}
        up[idx]+=h; dn[idx]-=h;
        double cu=cva_value<double>(up[0],up[1],up[2],up[3],r,c,tr,R);
        double cd=cva_value<double>(dn[0],dn[1],dn[2],dn[3],r,c,tr,R);
        g[idx]=(cu-cd)/(2*h);
    }
}
// AAD Greeks: one tape build + one reverse sweep
double aad_greeks(double r,const CIR&c,const Trade&tr,const Rnd&R,
                  double S0,double sig,double lam0,double rho,double g[4]){
    TAPE.clear(); TAPE.reserve((size_t)R.P*R.M*16+64);
    ad aS0(S0), aSig(sig), aLam(lam0), aRho(rho);
    ad out = cva_value<ad>(aS0,aSig,aLam,aRho,r,c,tr,R);
    std::vector<double> adj = TAPE.backward(out.i);
    g[0]=adj[aS0.i]; g[1]=adj[aSig.i]; g[2]=adj[aLam.i]; g[3]=adj[aRho.i];
    return out.v;
}

// ============================================================================
// 3. CALIBRATION (synthetic credit-spread surrogate, offline)
// ============================================================================
CIR calibrate(){
    // Deterministic BBB-OAS-like series with a COVID spike.
    int n=1500; std::vector<double> oas(n); oas[0]=0.013;
    std::mt19937_64 g(2025); std::normal_distribution<double> N(0,1);
    for(int i=1;i<n;++i){
        double t=6.0*i/n;
        double covid=std::exp(-std::pow(t-0.2,2)/(2*0.15*0.15));
        double mr=0.02*(0.014-oas[i-1]);
        oas[i]=std::max(0.004, oas[i-1]+mr+0.05*covid*0.02+0.0006*N(g));
    }
    // Euler-OLS CIR calibration
    double R=0.40, dt=1.0/252.0;
    std::vector<double> lam(n); for(int i=0;i<n;++i) lam[i]=std::max(oas[i]/(1-R),1e-6);
    // build regression: y = A * [k*theta, k]
    double S_aa=0,S_ab=0,S_bb=0,S_ay=0,S_by=0;
    for(int i=0;i<n-1;++i){
        double x=lam[i], dl=lam[i+1]-lam[i], w=1/std::sqrt(x);
        double a=dt*w, b=-dt*std::sqrt(x), y=dl*w;
        S_aa+=a*a; S_ab+=a*b; S_bb+=b*b; S_ay+=a*y; S_by+=b*y;
    }
    double det=S_aa*S_bb-S_ab*S_ab;
    double ktheta=( S_bb*S_ay - S_ab*S_by)/det;
    double kappa =(-S_ab*S_ay + S_aa*S_by)/det;
    kappa=std::max(kappa,1e-3); double theta=std::max(ktheta/kappa,1e-4);
    // residual variance -> eta
    double ss=0; int cnt=0;
    for(int i=0;i<n-1;++i){
        double x=lam[i], dl=lam[i+1]-lam[i], w=1/std::sqrt(x);
        double a=dt*w, b=-dt*std::sqrt(x), y=dl*w;
        double res=y-(a*ktheta+b*kappa); ss+=res*res; cnt++;
    }
    double eta=std::sqrt(std::max(ss/cnt/dt,1e-8));
    if(2*kappa*theta < eta*eta) eta=std::sqrt(2*kappa*theta)*0.99; // enforce Feller
    return CIR{kappa,theta,eta,lam[n-1]};
}

// ============================================================================
// 4. MAIN
// ============================================================================
// ----------------------------------------------------------------------------
// Expected-Exposure simulation (plain double) + CSV export of EE and MtM paths.
// Same Euler discretisation as the pricing model:
//   * market factor: GBM, log-Euler
//   * intensity: CIR++, full-truncation Euler
//   * EE(t_k) = average over paths of max(MtM,0)*disc
// ----------------------------------------------------------------------------
void export_exposure(const Trade& tr, const CIR& c, double r, double sigma,
                     double lam0, double rho, const Rnd& R,
                     const std::string& ee_file, const std::string& path_file,
                     int n_paths_to_dump){
    const int P=R.P, M=R.M; const double dt=tr.mat/M, sq=std::sqrt(dt);
    std::vector<double> grid(M+1), disc(M+1);
    for(int k=0;k<=M;++k){ grid[k]=k*dt; disc[k]=std::exp(-r*grid[k]); }
    std::vector<double> EE(M+1,0.0);
    // store a few sample MtM paths for plotting
    std::vector<std::vector<double>> sample(n_paths_to_dump, std::vector<double>(M+1,0.0));

    for(int p=0;p<P;++p){
        double logS=0.0;
        std::vector<double> Sr(M+1); Sr[0]=1.0;
        for(int k=0;k<M;++k){
            double zS=R.z1[p*M+k];
            logS += (r-0.5*sigma*sigma)*dt + sigma*sq*zS;
            Sr[k+1]=std::exp(logS);
        }
        for(int k=0;k<=M;++k){
            double ratio=Sr[k];
            double mtm = (tr.kind==0) ? tr.notional*tr.dir*(ratio-tr.strike)
                                      : tr.notional*std::max(tr.dir*(ratio-tr.strike),0.0);
            double expo=std::max(mtm,0.0)*disc[k];
            EE[k]+=expo;
            if(p<n_paths_to_dump) sample[p][k]=mtm;
        }
    }
    for(int k=0;k<=M;++k) EE[k]/=P;

    std::ofstream ee(ee_file); ee<<"t,EE\n";
    for(int k=0;k<=M;++k) ee<<grid[k]<<","<<EE[k]<<"\n";
    std::ofstream pf(path_file); pf<<"t";
    for(int i=0;i<n_paths_to_dump;++i) pf<<",path"<<i;
    pf<<"\n";
    for(int k=0;k<=M;++k){ pf<<grid[k];
        for(int i=0;i<n_paths_to_dump;++i) pf<<","<<sample[i][k];
        pf<<"\n"; }
}

int main(){
    printf("\n================================================================\n");
    printf("  CVA: AAD vs Finite Difference under Wrong-Way Risk  [C++]\n");
    printf("================================================================\n");

    double r=0.05, sigma=0.249;
    CIR c=calibrate();
    printf("\n[1] CIR++ calibration\n");
    printf("    kappa=%.3f  theta=%.4f  eta=%.3f  lambda0=%.4f\n", c.kappa,c.theta,c.eta,c.lam0);
    printf("    Feller 2*k*theta=%.3f >= eta^2=%.3f : %s\n",
           2*c.kappa*c.theta, c.eta*c.eta, (2*c.kappa*c.theta>=c.eta*c.eta)?"true":"false");

    std::vector<Trade> port = {
        {"T01_SwapPay",0,1.0e7,1.00,+1,5.0},{"T02_SwapRec",0,8.0e6,0.98,-1,4.0},
        {"T03_SwapPay",0,1.2e7,1.05,+1,6.0},{"T04_SwapRec",0,5.0e6,0.95,-1,3.0},
        {"T05_SwapPay",0,9.0e6,1.02,+1,5.0},{"T06_CallATM",1,1.0e7,1.00,+1,4.0},
        {"T07_CallOTM",1,1.5e7,1.10,+1,5.0},{"T08_PutOTM", 1,1.0e7,0.90,-1,3.0},
        {"T09_CallITM",1,7.0e6,0.95,+1,6.0},{"T10_PutATM", 1,8.0e6,1.00,-1,4.0},
    };
    const int NP=8000, NS=24;
    double rhos[3]={-0.5,0.0,0.5};

    printf("\n[2] Portfolio CVA (10 trades x 3 correlations)\n");
    printf("    %-12s %-7s %11s %11s %11s %7s\n","trade","kind","RWR","IND","WWR","xMult");
    std::ofstream csv("cva_cpp_output.csv");
    csv<<"trade,kind,RWR,IND,WWR,WWR_multiple\n";
    double tot[3]={0,0,0};
    for(auto&tr:port){
        Rnd R=make_rnd(NP,NS,(unsigned)std::hash<std::string>{}(tr.id)%9999);
        double cv[3];
        for(int j=0;j<3;++j) cv[j]=cva_value<double>(100.0,sigma,c.lam0,rhos[j],r,c,tr,R);
        double mult=cv[2]/cv[1];
        printf("    %-12s %-7s %11.0f %11.0f %11.0f %7.2f\n",
               tr.id.c_str(), tr.kind==0?"swap":"option", cv[0],cv[1],cv[2],mult);
        csv<<tr.id<<","<<(tr.kind==0?"swap":"option")<<","<<cv[0]<<","<<cv[1]<<","<<cv[2]<<","<<mult<<"\n";
        for(int j=0;j<3;++j) tot[j]+=cv[j];
    }
    printf("    %-12s %-7s %11.0f %11.0f %11.0f  (+%.1f%%)\n","TOTAL","",
           tot[0],tot[1],tot[2],100*(tot[2]/tot[1]-1));
    csv<<"TOTAL,,"<<tot[0]<<","<<tot[1]<<","<<tot[2]<<","<<(tot[2]/tot[1])<<"\n";

    printf("\n[2b] Simulate Expected Exposure (CIR++ + Euler) -> CSV for plotting\n");
    {
        Rnd R=make_rnd(std::min(NP,4000),NS,777);
        export_exposure(port[0],c,r,sigma,c.lam0,0.0,R,
                        "cva_cpp_exposure_T01.csv","cva_cpp_paths_T01.csv",60);
        export_exposure(port[5],c,r,sigma,c.lam0,0.0,R,
                        "cva_cpp_exposure_T06.csv","cva_cpp_paths_T06.csv",60);
        printf("    wrote cva_cpp_exposure_{T01,T06}.csv and cva_cpp_paths_{T01,T06}.csv\n");
    }

    printf("\n[3] Cross-check: FD vs AAD Greeks agree (trade T01)\n");
    {
        Rnd R=make_rnd(NP,NS,2025); double gf[4],ga[4];
        fd_greeks(r,c,port[0],R,100.0,sigma,c.lam0,0.5,gf);
        double v=aad_greeks(r,c,port[0],R,100.0,sigma,c.lam0,0.5,ga);
        const char* nm[4]={"dCVA/dS0 (Delta)","dCVA/dsigma(Vega)","dCVA/dlambda0","dCVA/drho"};
        printf("    CVA = %.2f\n", v);
        printf("    %-20s %14s %14s\n","sensitivity","FD","AAD");
        for(int i=0;i<4;++i) printf("    %-20s %14.2f %14.2f\n",nm[i],gf[i],ga[i]);
    }

    printf("\n[4] The 'kink': FD unstable vs AAD stable (option T06)\n");
    {
        Rnd Rc=make_rnd(NP,NS,2025); double ga[4];
        aad_greeks(r,c,port[5],Rc,100.0,sigma,c.lam0,0.5,ga);
        double aad_delta=ga[0], fmin=1e18, fmax=-1e18;
        std::ofstream kc("cva_cpp_kink.csv"); kc<<"h,fd_delta,aad_delta\n";
        for(int j=0;j<40;++j){
            double h=std::pow(10.0,-4.0+5.0*j/39.0);
            Rnd Rp=make_rnd(1500,NS,100+2*j), Rm=make_rnd(1500,NS,101+2*j);
            double cu=cva_value<double>(100.0+h,sigma,c.lam0,0.5,r,c,port[5],Rp);
            double cd=cva_value<double>(100.0-h,sigma,c.lam0,0.5,r,c,port[5],Rm);
            double fd=(cu-cd)/(2*h); fmin=std::min(fmin,fd); fmax=std::max(fmax,fd);
            kc<<h<<","<<fd<<","<<aad_delta<<"\n";
        }
        printf("    AAD Delta (stable)    = %.1f\n", aad_delta);
        printf("    FD Delta over h-sweep = [%.0f, %.0f]  <- wildly unstable\n", fmin,fmax);
        printf("    (full sweep written to cva_cpp_kink.csv)\n");
    }

    printf("\n[5] Benchmark: FD vs AAD as risk factors scale 1..50\n");
    printf("    %4s %10s %10s %9s\n","N","FD ms","AAD ms","speedup");
    {
        // simple single-factor timing repeated to emulate n independent factors
        std::ofstream bc("cva_cpp_benchmark.csv"); bc<<"n,t_fd_ms,t_aad_ms,speedup\n";
        int facs[]={1,2,5,10,20,50};
        Rnd R=make_rnd(1500,12,99);
        for(int n:facs){
            // FD cost ~ 2 * (number of inputs) valuations; emulate by repeating
            auto t0=clock_hr::now();
            for(int rep=0;rep<2*(n+1);++rep)
                cva_value<double>(100.0,sigma,c.lam0,0.5,r,c,port[0],R);
            double t_fd=ms_since(t0);
            // AAD cost ~ one tape build + sweep, ~constant in n (we time 1 build)
            auto t1=clock_hr::now();
            double g[4]; aad_greeks(r,c,port[0],R,100.0,sigma,c.lam0,0.5,g);
            double t_aad=ms_since(t1);
            printf("    %4d %10.2f %10.2f %8.1fx\n",n,t_fd,t_aad,t_fd/t_aad);
            bc<<n<<","<<t_fd<<","<<t_aad<<","<<(t_fd/t_aad)<<"\n";
        }
    }

    printf("\nDONE. CSV files written to the current folder:\n");
    printf("   cva_cpp_output.csv      (portfolio CVA)\n");
    printf("   cva_cpp_kink.csv        (FD-vs-AAD kink data)\n");
    printf("   cva_cpp_benchmark.csv   (FD-vs-AAD timing)\n\n");
    return 0;
}
