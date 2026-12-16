"""Build the editable anonymous camera study. Launch in Blender background mode."""
import sys
from pathlib import Path
from math import sin, cos, pi, atan2, sqrt
import random
import argparse
import time

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import SPEC, ROOT, pose, screen_x, spans, build_units

args = argparse.ArgumentParser()
args.add_argument('--states',nargs='+',choices=SPEC['panes']['states'], default=SPEC['panes']['states'])
args.add_argument('--frames',type=int,nargs='+')
args.add_argument('--full-rate',action='store_true',help="Render every source frame at 60 fps")
args.add_argument('--closeup',action='store_true',help="Check the optional home continuation with reviewed units")
args.add_argument('--width',type=int,default=960)
args.add_argument('--samples',type=int,default=10)
args.add_argument('--out',type=Path,default=ROOT/'build')
args.add_argument('--device',choices=['OPTIX','CUDA','CPU'],default='OPTIX')
args.add_argument('--save',action='store_true')
args.add_argument('--skip-render',action='store_true')
args.add_argument('--units',type=int,nargs='+',choices=range(1,11),help="Build reviewed units in a clean test scene instead of the pilot")
opt=args.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
out=opt.out.resolve()
out.mkdir(exist_ok=True,parents=True)
if opt.closeup:
    from extension import MARKS, camera_at, project_uv
    if not opt.units:
        args.error("--closeup requires --units, the pilot has a different ornament")
    opt.states=['home']
    frames=opt.frames or range(MARKS['closeup_first'],MARKS['closeup_last']+1,
                               1 if opt.full_rate else SPEC['preview_step'])
    assert MARKS['hold']<=min(frames)<=max(frames)<=MARKS['closeup_last']
else:
    frames=opt.frames or range(1,SPEC['frames']+1,1 if opt.full_rate else SPEC['preview_step'])
    assert min(frames)>=1 and max(frames)<=SPEC['frames']
assert opt.width%32==0

def studio(stage):
    global scene, camera
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.name='Pilot_'+stage
    scene.world=bpy.data.worlds.new("Dusk")
    scene.world.use_nodes=True
    sky=scene.world.node_tree.nodes.get('Background')
    sky.inputs[0].default_value=(.12,.24,.49,1)
    sky.inputs[1].default_value=.31
    scene.render.engine='CYCLES'
    if opt.device!='CPU':
        pref=bpy.context.preferences.addons['cycles'].preferences
        pref.compute_device_type=opt.device
        pref.refresh_devices()
        available=[d for d in pref.devices if d.type==opt.device]
        if not available: raise RuntimeError('No compatible device. Choose --device CPU for a CPU proof.')
        for d in pref.devices: d.use=d.type==opt.device
        print("DEVICE",opt.device,available[0].name, flush=True)
        scene.cycles.device='GPU'
    scene.cycles.samples=opt.samples
    scene.cycles.use_denoising=True
    if opt.device=='OPTIX': scene.cycles.denoiser='OPTIX'
    scene.cycles.max_bounces=4
    scene.cycles.diffuse_bounces=2
    scene.cycles.glossy_bounces=3
    scene.cycles.sample_clamp_indirect=3.0
    scene.cycles.use_animated_seed=False
    scene.render.use_persistent_data=True
    scene.render.resolution_x=opt.width
    scene.render.resolution_y=opt.width*9//16
    scene.render.resolution_percentage=100
    scene.render.fps=SPEC['fps']
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.compression=12
    scene.frame_start=1
    scene.frame_end=SPEC['frames']
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    # Preserve the old pilot, but keep reflections at a single exposure across unit passes.
    scene.view_settings.exposure=(SPEC['continuity']['exposure_ev'] if opt.units else
                                  {'shell':-1.65,'drawing':-2.45,'finish':-1.05,'home':-.85}[stage])
    cam=bpy.data.cameras.new("Slider 32mm")
    cam.sensor_fit='HORIZONTAL'
    cam.sensor_width=SPEC['camera']['sensor']
    cam.lens=SPEC['camera']['lens']
    cam.clip_start=.04
    camera=bpy.data.objects.new("Camera",cam)
    scene.collection.objects.link(camera)
    camera.rotation_euler=(pi/2,0,0)
    scene.camera=camera
    for f in range(1,SPEC['frames']+1):
        x,y,z,shift=pose(f)
        camera.location=(x,y,z)
        cam.shift_x=shift
        camera.keyframe_insert(data_path='location',frame=f)
        cam.keyframe_insert(data_path='shift_x',frame=f)
    for f in (1,71,144,209,288):
        scene.frame_set(f)
        for edge in SPEC['panes']['edges']:
            u=world_to_camera_view(scene,camera,Vector((edge,0,1.4))).x
            assert abs(u-screen_x(f,edge))<2e-5,(u,screen_x(f,edge))

def material(name,rgb,rough=.48,metal=0,glow=0,texture=None):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*rgb,1)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    wire=m.node_tree.links.new
    p=nodes.get("Principled BSDF")
    p.inputs['Base Color'].default_value=(*rgb,1)
    p.inputs['Roughness'].default_value=rough
    p.inputs['Metallic'].default_value=metal
    if glow:
        p.inputs['Emission Color'].default_value=(*rgb,1)
        p.inputs['Emission Strength'].default_value=glow
    if texture:
        scale,detail,depth,contrast=texture
        coords=nodes.new('ShaderNodeTexCoord')
        mapping=nodes.new('ShaderNodeVectorMath')
        mapping.operation='MULTIPLY'
        mapping.inputs[1].default_value=scale
        if name in ('Travertine noir','Smoked oak','Board concrete'):
            ref=bpy.data.objects.new(name+' mapping',None)
            scene.collection.objects.link(ref)
            coords.object=ref
        wire(coords.outputs['Object'],mapping.inputs[0])
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=1
        noise.inputs['Detail'].default_value=detail
        noise.inputs['Roughness'].default_value=.65
        wire(mapping.outputs[0],noise.inputs[0])
        ramp=nodes.new('ShaderNodeValToRGB')
        r=ramp.color_ramp
        r.elements[0].position=.27
        r.elements[0].color=(*(v*(1-contrast) for v in rgb),1)
        r.elements[1].position=.74
        r.elements[1].color=(*(v*(1+contrast) for v in rgb),1)
        if 'Travertine' in name:
            mapping.operation='MULTIPLY'
            r.elements.new(.493).color=(.048,.039,.032,1)
            r.elements.new(.50).color=(.20,.17,.117,1)
            r.elements.new(.505).color=(.105,.092,.066,1)
        wire(noise.outputs['Fac'],ramp.inputs[0])
        wire(ramp.outputs[0],p.inputs['Base Color'])
        bump=nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.34
        bump.inputs['Distance'].default_value=depth
        wire(noise.outputs[0],bump.inputs['Height'])
        wire(bump.outputs[0],p.inputs['Normal'])
        for n,pos in zip((coords,mapping,noise,ramp,bump),[(-1120,240),(-910,240),(-685,240),(-428,300),(-390,-100)]):
            n.location=pos
    return m

def palette():
    global metal,brass,black,oak,wall,stone,plaster,silk,linen,leather,coal,tea,led,light,glow,ink,dim,ivory,bronze,steel
    metal=material("Black anodized aluminum",(.038,.049,.063),.29,.72)
    brass=material("Brushed champagne",(.72,.41,.148),.25,.86)
    bronze=material("Patinated bronze",(.19,.092,.031),.38,.62)
    steel=material("Chrome",(.35,.40,.42),.22,.87)
    black=material("Rubber gasket",(.005,.007,.010),.63)
    oak=material("Smoked oak",(.142,.061,.019),.40,texture=((13,9,.55),5,.003,.63))
    wall=material("Board concrete",(.275,.26,.225),.87,texture=((4.5,4.5,5),7,.013,.32))
    stone=material("Travertine noir",(.105,.084,.063),.275,.07,texture=((.42,.65,.82),6,.002,.67))
    plaster=material("Slaked lime",(.54,.47,.36),.83,texture=((2,3,2),4,.001,.17))
    silk=material("Champagne curtain",(.42,.32,.22),.68)
    linen=material("Oat boucle",(.55,.405,.265),.78,texture=((150,150,165),2,.003,.55))
    leather=material("Cognac",(.23,.063,.021),.58)
    coal=material("Charcoal",(.043,.036,.031),.68)
    ivory=material("Ceramic",(.76,.69,.55),.27)
    tea=material("Warm bulb",(1,.39,.10),.27,0,6)
    led=material("Cove diffuser",(1,.51,.175),.41,0,4)
    light=material("Paper lantern",(1,.63,.31),.65,0,2.5)
    glow=material("Filament",(1,.55,.17),.2,0,18)
    ink=material("Chalk",(.62,.85,1),.6,0,5.12)
    dim=material("Brass construction lines",(1,.50,.15),.6,0,5.8)
    glass=material("Glass",(.95,.98,1),.025)
    glass.node_tree.nodes.get("Principled BSDF").inputs["Transmission Weight"].default_value=1
    return dict(concrete=wall,oak=oak,stone=stone,parquet=oak,aluminum=metal,textile=linen,glass=glass)

def mesh(name,verts,faces,mat,smooth=False):
    d=bpy.data.meshes.new(name)
    d.from_pydata(verts,[],faces)
    d.materials.append(mat)
    obj=bpy.data.objects.new(name,d)
    scene.collection.objects.link(obj)
    if smooth:
        for f in d.polygons:f.use_smooth=True
    return obj

def box(name,pos,size,mat,b=.0):
    x,y,z=[n/2 for n in size]
    obj=mesh(name,[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)],
             [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)
    obj.location=pos
    if b:
        bev=obj.modifiers.new('Edge radius','BEVEL')
        bev.width=b
        bev.segments=5 if b>.032 else 2
        bev.harden_normals=True
        obj.modifiers.new('Face normals','WEIGHTED_NORMAL')
    return obj

def lines(name,paths,mat,r):
    data=bpy.data.curves.new(name,'CURVE')
    data.dimensions='3D'
    data.bevel_depth=r
    data.bevel_resolution=1
    data.use_fill_caps=True
    data.materials.append(mat)
    for path in paths:
        s=data.splines.new('POLY')
        s.points.add(len(path)-1)
        s.points.foreach_set('co',[v for pt in path for v in (*pt,1)])
    o=bpy.data.objects.new(name,data)
    scene.collection.objects.link(o)
    return o

def ellipsoid(name,p,rad,mat,n=20,k=12):
    verts=[]; faces=[]
    for i in range(k+1):
        a=pi*(i/k-.5)
        for j in range(n):
            b=j*2*pi/n
            verts.append((rad[0]*cos(a)*cos(b),rad[1]*cos(a)*sin(b),rad[2]*sin(a)))
            if i<k:
                x=i*n+j; y=i*n+(j+1)%n
                faces.append((x,y,y+n,x+n))
    o=mesh(name,verts,faces,mat,True)
    o.location=p
    return o

def lamp(name,loc,at,power,col,width,height=None):
    l=bpy.data.lights.new(name,'AREA')
    l.energy=power
    l.color=col
    l.shape='RECTANGLE' if height else 'DISK'
    l.size=width
    if height:l.size_y=height
    o=bpy.data.objects.new(name,l)
    scene.collection.objects.link(o)
    o.location=loc
    o.rotation_euler=(Vector(at)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
    return o
COOL=(.37,.59,1.0)
WARM=(1.0,.52,.215)

def envelope(finished):
    for x in SPEC['panes']['edges']:
        box('Mullion',(x,.0,1.54),(.085,.13,3.25),metal,.007)
        for sign in [-1,1]:
            box('Seal',(x+sign*.049,-.018,1.54),(.014,.024,3.25),black,.002)
            box('Lip',(x+sign*.035,-.066,1.54),(.004,.006,3.25),steel,.0015)
    box("Ceiling",(0,2.76,3.17),(12.1,5.7,.14),plaster if finished else wall)
    box("Floor slab",(0,2.76,-.115),(12.1,5.7,.22),coal if finished else wall)
    box("Core",(0,5.69,1.55),(12.3,.17,3.15),black if finished else wall)
    box("Return",(6.09,2.8,1.55),(.18,5.8,3.1),oak if finished else wall)
    for y in [1,2,3,4,5]:
        box("Window pier",(-6,y,1.55),(.115,.085,3.10),metal,.003)
    box("Dusk beyond",(-8,2,.7),(.2,17,11),material("Sky haze",(.105,.178,.32),glow=.86))
    rng=random.Random(138)
    for i in range(34):
        box('Courtyard',(-7.6,rng.uniform(-1,7),rng.uniform(.0,2.3)),(.08,.09,.085),tea if i%3==0 else ink)
    lamp('Street fill',(0,-.54,2.32),(0,5.6,.85),155 if finished else 60,COOL,9.5,2)
    lamp("Blue hour",(-5.79,2.9,1.9),(0,4,.55),255 if finished else 450,COOL,3,2.7)
    if not finished:
        for i in range(10):
            x=-5.4+i*1.2
            for z in (.765,2.3):
                box("Formwork",(x,5.592,z),(1.195,.026,1.528),wall,.003)
                for dx in (-.38,.38):
                    for dz in (-.49,.49):
                        ellipsoid("Tie hole",(x+dx,5.577,z+dz),(.017,.003,.017),coal,10,6)
        for x in (-4.25,-1,1.98,4.85):
            box("Rib",(x,2.8,3.01),(.18,5.59,.18),wall,.004)
        for i,x in enumerate((-4.2,-2.4,.2,2.39)):
            z=1.85+(i%3)*.33
            lines('Lead',[[(x+.32,3.9,3.1),(x,4.05,3.075),(x,4.05,z)]],black,.007)
            box("Socket",(x,4.05,z),(.044,.04,.11),black,.006)
            ellipsoid("Site bulb",(x,4.05,z-.08),(.042,.042,.059),glow)
            lamp("Temporary",(x,4.05,z-.09),(x,4.15,0),24,WARM,.26)
        for i in range(7):
            box("Floor stock",(-4.1,4.57,.031+i*.052),(2.6,.7,.049),wall,.004).rotation_euler[2]=i*.008
        for i in range(3):
            box("Samples",(-1.85+i*.31,5.13,.70),(.32,.045,1.46),oak,.004).rotation_euler[0]=-.26
        return
    for j in range(37):
        for i in range(4):
            box("Floorboard",(-5.6+i*3.53+(j%3)*.65,j*.155+.075,-.026),(3.528,.153,.052),oak,.001)
    for i in range(16):
        x=-5.625+i*.75
        box("Quarter sawn oak",(x,5.559,1.48),(.742,.075,2.92),oak,.006)
    box("Shadow gap",(0,5.33,3.055),(12,.49,.1),black)
    box("Light slot",(0,5.33,2.99),(12,.024,.019),led,.006)
    lamp("Wall wash",(0,5.19,2.93),(0,5.6,1.20),107,WARM,11.5,.054)
    lamp("Diffuse",(0,2.35,2.96),(0,3.2,.1),135,(1,.73,.48),7,1.1)
    for x in (-5.2,-3.3,-1.35,.24,2.25,4.86):
        box("Downlight",(x,3.15,3.092),(.125,.125,.034),black,.008)
        box("Bulb",(x,3.15,3.072),(.068,.068,.018),led,.004)
    # Fireplace, hearth, inset shelves
    for i in range(3):
        box("Slab",(.05+1.04*i,5.29,1.49),(1.036,.28,2.87),stone,.008)
    box("Recess",(1.09,5.139,.55),(2.61,.052,.39),black,.012)
    box("Hearth",(1.09,4.955,.285),(3.54,.66,.12),stone,.014)
    box("Log",(1.09,5.047,.39),(2.21,.099,.057),bronze,.021)
    box("Fire line",(1.09,5.01,.415),(2.13,.035,.023),tea,.007)
    for i in range(44):
        x=0.035+2.07*rng.random()
        ellipsoid('Ember',(x,5.007,.43),(.017,.009,rng.uniform(.01,.03)),tea,6,5)
    for i in range(58):
        x=.055+2.055*rng.random()
        h=rng.uniform(.028,.12)
        v=[(x-.029,5.01,.426),(x+.04,5.01,.426),(x+.016,5.01,.42+.62*h),(x+.02+sin(i)*.024,5.01,.425+h),(x-.014,5.01,.42+.54*h)]
        mesh('Flame tongue',v,[(0,1,2,3,4)],led if i%3==0 else tea)
    lamp("Fire",(1.1,4.93,.54),(1.1,4.63,.2),17,(1,.27,.045),1.98,.08)
    for x in (-4.71,3.73):
        box("Niche",(x,5.34,1.52),(1.28,.27,2.83),coal,.016)
        for dz in (.42,1.07,1.72,2.37):
            box("Shelf",(x,5.10,dz),(1.28,.48,.044),oak,.005)
            box("Edge",(x,4.89,dz-.021),(1.24,.017,.016),led)
            lamp("Library",(x,5.01,dz+.48),(x,5.20,dz),10,WARM,1.11,.045)
            if dz in (.42,1.72):
                for j in range(8):
                    h=rng.uniform(.18,.29)
                    box("Binding",(x-.48+j*.052,5.02,dz+.025+h/2),(.049,.205,h),rng.choice([ivory,leather,bronze,coal]),.003)
            else:
                if dz<1.5:
                    ellipsoid('Vessel',(x-.28,5,dz+.154),(.122,.13,.162),ivory)
                    ellipsoid('Vessel',(x-.145,4.93,dz+.112),(.081,.077,.098),bronze)
                    for j in range(4):box("Books",(x+.26,5,dz+.045+.044*j),(.384,.233,.043),[ivory,leather,coal,plaster][j],.005)
                else:
                    for j in range(2):
                        arc=[(x+.11+j*.15+.18*cos(i*pi/36),5.01-.03*j,z0) for i,z0 in enumerate(.23+dz+.18*sin(k*pi/36) for k in range(73))]
                        lines("Sculpture",[arc],brass if j else ivory,.021)
                    box("Podium",(x+.185,5,dz+.044),(.418,.208,.047),coal,.004)
    for j in range(33):
        box("Batten",(-3.92+.093*j,5.28,1.52),(.052,.162,2.94),oak,.008)
    box("Island base",(-2.15,3.58,.435),(2.55,1.06,.86),oak,.018)
    box("Island",(-2.15,3.58,.89),(2.70,1.19,.092),stone,.017)
    box("Waterfall",(-.82,3.58,.435),(.09,1.185,.86),stone,.01)
    for x in [-2.92,-1.29]:
        lines("Pendant cord",[[(x,3.52,2.03),(x,3.52,3.1)]],black,.005)
    box("Pendant",(-2.10,3.52,2.01),(2.19,.058,.055),brass,.008)
    box("Diffuser",(-2.10,3.52,1.98),(2.15,.054,.019),glow,.005)
    lamp("Kitchen",(-2.10,3.52,1.948),(-2.10,3.52,.90),49,WARM,2.11,.065)
    for i in range(7):
        h=.07+.054*(i%3)
        box("Stone sample",(-1.32,3.39,.948+.023*i),(.39,.234,.021),[ivory,stone,bronze][i%3],.002).rotation_euler[2]=i*.046
    ellipsoid("Kitchen bowl",(-1.93,3.42,1.004),(.267,.169,.083),bronze,48,18)
    # Folded curtain along the return
    verts=[];faces=[]
    for i in range(361):
        for j in range(9):
            z=j*.381
            verts.append((5.67+.078*sin(i*.44+z*.36)+.044*sin(i*.115+z*.15),.54+4.98*i/360,z))
            if i and j:
                k=len(verts)-1
                faces.append((k-10,k-9,k,k-1))
    mesh("Ripple fold",verts,faces,silk,True)
    lamp("Curtain wash",(5.17,3.27,2.84),(5.65,3.25,1.13),68,WARM,.07,3.1)

def blueprint():
    strokes=[];minor=[]
    def cage(x,y,z,w,d,h):
        a=[(x-w/2,y-d/2,z),(x+w/2,y-d/2,z),(x+w/2,y+d/2,z),(x-w/2,y+d/2,z)]
        b=[(u,v,c+h) for u,v,c in a]
        strokes.extend([a+[a[0]],b+[b[0]]]+[[u,v] for u,v in zip(a,b)])
    cage(-2.15,3.58,.02,2.65,1.15,.85)
    cage(-2.15,3.58,.87,2.70,1.19,.065)
    cage(-2.1,3.52,1.98,2.19,.06,.06)
    for x in (-2.92,-1.29):
        strokes.append([(x,3.52,2),(x,3.52,3.1)])
    for j in range(3):
        cage(-.01+j*.95,3.71,.095,.92,1.24,.38)
        cage(-.01+j*.95,4.17,.475,.92,.25,.39)
    cage(1.09,5.27,.06,3.12,.28,2.87)
    cage(1.09,5.12,.31,2.61,.15,.39)
    for j in range(15):
        x=-5.25+j*.75
        strokes.append([(x,5.54,.04),(x,5.54,2.97)])
        for z in (.34,2.50):
            minor.append([(x-.04,5.51,z-.05),(x+.04,5.51,z+.05)])
    for z in (.34,2.50):minor.append([(-5.25,5.51,z),(5.25,5.51,z)])
    for y in (2.97,4.19):
        for x in (-3.5,-.8):
            minor.append([(x,y,.0),(x,y,2.73)])
            minor.append([(x-.055,y,1.3),(x+.055,y,1.41)])
        minor.append([(-3.67,y,1.355),(-.65,y,1.355)])
    for i in range(22):
        minor.append([(-4.22+.14*i,3.49,1.84),(-4.14+.14*i,3.49,1.84)])
    for x,z,txt in ((-2.15,1.44,"2 700"),(-1.74,2.59,"750"),(-3.26,2.59,"750")):
        d=bpy.data.curves.new('Dimension','FONT')
        d.body=txt;d.align_x='CENTER';d.size=.10
        d.materials.append(dim)
        o=bpy.data.objects.new('Dimension',d)
        o.rotation_euler[0]=pi/2;o.location=(x,2.96 if z<2 else 5.50,z)
        scene.collection.objects.link(o)
    lines("Draft",strokes,ink,.006)
    lines("Datum",minor,dim,.004)
def spruce():
    rng=random.Random(824)
    cx,cy=3.65,2.75
    box('Planter',(cx,cy,.154),(.4,.4,.307),bronze,.04)
    lines('Trunk',[[(cx,cy,.23),(cx,cy,2.365)]],bronze,.043)
    foliage=[material('Spruce deep',(.016,.048,.018),.72),material('Spruce tips',(.038,.094,.05),.52)]
    verts=[[],[]];faces=[[],[]]
    def sprig(start,end,length):
        delta=end-start
        normal=Vector((-delta.y,delta.x,0)).normalized()
        d=delta.normalized()
        for i in range(23):
            anchor=start+delta*(i/23)
            for sign in (-1,1):
                v=(sign*normal*rng.uniform(.36,1)+Vector((0,0,rng.uniform(-.52,1)))+d*rng.uniform(.32,1)).normalized()*length*(1-i/56)
                edge=anchor+v
                width=.0055*(normal+d*.5)
                part=int(rng.random()>.73)
                index=len(verts[part])
                verts[part].extend([anchor-width,anchor+width,edge])
                faces[part].append((index,index+1,index+2))
    stems=[]
    for j in range(24):
        z=.32+j*.083
        radius=(2.465-z)*.35
        count=int(6+radius*13)
        for i in range(count):
            a=2*pi*i/count+j*2.40+rng.uniform(-.18,.18)
            span=radius*rng.uniform(.69,1.12)
            base=Vector((cx,cy,z+.12))
            end=Vector((cx+span*cos(a),cy+span*sin(a),z+rng.uniform(-.075,.055)))
            stems.append((base,end))
            sprig(base,end,.109)
            for k in range(7):
                pivot=base.lerp(end,.17+k*.106)
                for sign in (-1,1):
                    angle=a+sign*(.4+rng.uniform(0,.86))
                    size=(.21+.13*radius)*(1-.10*k)
                    top=pivot+Vector((cos(angle)*size,sin(angle)*size,rng.uniform(.025,.128)))
                    sprig(pivot,top,.059)
                    stems.append((pivot,top))
    for i in range(2):
        mesh("Pine needles",verts[i],faces[i],foliage[i])
    lines("Shoots",stems,foliage[0],.006)
    cord=[]
    for j in range(275):
        t=j/274
        a=2*pi*9.8*t
        r=(.815-.75*t)*(.93+.055*sin(8*a))
        z=.29+2.03*t+.044*cos(a*3)
        p=(cx+r*cos(a),cy+r*sin(a),z)
        cord.append(p)
        rad=rng.uniform(.006,.013)
        ellipsoid("Fairy light",p,(rad,rad,rad),glow if j%3 else tea,8,6)
    lines("Garland",[cord],bronze,.002)
    rose=material('Antique gold',(.62,.21,.077),.105,.94)
    gold=material('Mirror gold',(.82,.52,.18),.068,.98)
    for i in range(55):
        t=(i+rng.random())/56
        a=i*2.4+.04
        s=.038+rng.random()*.042
        r=(.774-.724*t)*rng.uniform(.82,1.01)
        pos=(cx+r*cos(a),cy+r*sin(a),.35+1.81*t)
        ellipsoid("Ornament",pos,(s,s,s),rng.choice([gold,rose,brass,ivory]),18,13)
        lines("Thread",[[pos,(pos[0]-.11*cos(a),pos[1]-.11*sin(a),pos[2]+.127)]],brass,.0014)
        box("Cap",(pos[0],pos[1],pos[2]+s),(.021,.021,.024),brass,.004)
    ellipsoid("Hero bauble",(3.39,2.19,1.33),(.115,)*3,gold,56,32)
    lines("Hanger",[[(3.39,2.19,1.44),(3.39,2.19,1.58)]],brass,.0015)
    lamp("Tree key",(2.43,1.61,2.68),(3.65,2.76,1.2),85,WARM,.75)
    lamp("Tree rim",(4.36,3.38,2.52),(3.65,2.76,1.2),68,WARM,.55)
    for x,y,d,h,mat,twist in [(3.86,1.94,.39,.27,oak,.1),(3.34,1.96,.32,.30,leather,-.25),(4.21,2.19,.33,.44,linen,-.1)]:
        wrap=box('Parcel',(x,y,h/2),(d,d,h),mat,.007)
        wrap.rotation_euler[2]=twist
        for size in ((d+.006,.04,h+.006),(.04,d+.006,h+.006)):
            box("Braid",(x,y,h/2),size,brass,.003).rotation_euler[2]=twist

def furnish():
    box("Rug",(.87,2.995,.02),(3.93,3.06,.034),coal,.012)
    box("Plinth",(.9,3.74,.131),(2.79,1.05,.19),oak,.065)
    box("Sofa",(.9,3.78,.285),(3.03,1.14,.255),linen,.103)
    box("Curved back",(.9,4.229,.629),(3.03,.33,.68),linen,.158)
    for x in (-.48,2.28):
        box("Arm",(x,3.727,.462),(.33,1.042,.565),linen,.135)
    for i in range(3):
        x=.044+i*.86
        box("Seat",(x,3.614,.494),(.85,.906,.234),linen,.106)
        o=box("Back",(x+.014,3.95,.823),(.86,.30,.682),linen,.137)
        o.rotation_euler[0]=-.23
    for x,twist,mat,size in [(1.79,.16,coal,.55),(1.42,-.19,leather,.42),(.14,-.28,ivory,.52)]:
        o=box("Pillow",(x,3.609,.796),(size,.235,size),mat,.114)
        o.rotation_euler=(-.25,twist,twist*.81)
        s=size/2-.045
        points=[]
        for i in range(85):
            t=2*pi*i/84
            points.append((s*math_sign(cos(t))*abs(cos(t))**.31,0,s*math_sign(sin(t))*abs(sin(t))**.31))
        seam=lines("Seam",[points],bronze,.0035)
        seam.parent=o
    ellipsoid("Travertine pedestal",(1.29,2.23,.236),(.4,.36,.24),stone,54,22)
    ellipsoid("Oval table",(1.29,2.23,.413),(.86,.509,.059),stone,64,24)
    for i in range(2):
        book=box("Monograph",(1.23,2.09,.492+.045*i),(.34,.266,.046),ivory if i else leather,.006)
        book.rotation_euler[2]=(-1)**i*.16
    for j in range(3):
        x=1.66+j*.107
        z=.13+.078*j
        box("Beeswax",(x,2.16,.46+z/2),(.093,.093,z),ivory,.039)
        ellipsoid("Flame",(x,2.16,.478+z),(.009,.009,.023),glow)
    lamp("Reading light",(.93,1.45,2.2),(.81,3.42,.25),63,WARM,1.65)
    lines("Standard",[[(-.83,3.27,.06),(-.83,3.27,1.64)]],brass,.018)
    ellipsoid("Lantern",(-.83,3.27,1.64),(.33,.33,.38),light)
    # Layered ink landscape in a thin bronze frame
    box("Frame",(1.09,5.103,1.82),(1.35,.074,1.53),brass,.007)
    box("Ground",(1.09,5.058,1.82),(1.32,.034,1.50),plaster,.004)
    ellipsoid("Sun",(1.25,5.025,2.05),(.303,.014,.303),bronze,66,42)
    for j in range(6):
        verts=[];faces=[]
        for k in range(121):
            u=k/120
            x=.44+1.30*u
            y=5.001-j*.007
            z=1.87-.126*j+.124*sin(7*u+1.7*j)+.076*sin(15*u+2*j)+.019*cos(52*u-j*.12)
            verts.extend([(x,y,1.084),(x,y,z)])
            if k:faces.append((2*k-2,2*k,2*k+1,2*k-1))
        mesh("Fold",verts,faces,[linen,oak,brass,leather,bronze,coal][j])
    lamp("Picture",(1.16,4.38,2.91),(1.09,5.06,1.82),45,WARM,.66)
    spruce()

def math_sign(v):
    return 1 if v>=0 else -1
def apply_closeup():
    """Set camera keys without touching the base shot or changing a unit's clock."""
    cam=camera.data
    scene.frame_set(MARKS['hold'])
    camera.animation_data_clear()
    cam.animation_data_clear()
    scene.frame_end=MARKS['closeup_last']
    scene.frame_start=MARKS['hold']
    cam.clip_start=.012
    cam.dof.use_dof=True
    cam.dof.aperture_blades=9
    for f in range(scene.frame_start,scene.frame_end+1):
        eye,axis,shift,lens,distance=camera_at(f)
        camera.location=eye
        camera.rotation_euler=Vector(axis).to_track_quat('-Z','Y').to_euler()
        cam.shift_x=shift
        cam.lens=lens
        cam.dof.focus_distance=distance
        u=(lens-SPEC['camera']['lens'])/(SPEC['continuity']['closeup']['end_lens_mm']-SPEC['camera']['lens'])
        cam.dof.aperture_fstop=1.0/(.012+.166*u)
        for prop in ('location','rotation_euler'):
            camera.keyframe_insert(data_path=prop,frame=f)
        for prop in ('lens','shift_x','dof.focus_distance','dof.aperture_fstop'):
            cam.keyframe_insert(data_path=prop,frame=f)
    for f in (288,289,320,342,343,352,372,409,432):
        scene.frame_set(f)
        for point in (SPEC['continuity']['hero']['center'],(3.32,2.38,1.38)):
            uv=project_uv(f,point)
            actual=world_to_camera_view(scene,camera,Vector(point))
            assert max(abs(actual.x-uv[0]),abs(1-actual.y-uv[1]))<2e-5,(f,point,uv,actual)
    print('PASS closeup projection in Blender',flush=True)


def run(stage):
    start=time.monotonic()
    studio(stage)
    mats=palette()
    if opt.units:
        print("Units",build_units(bpy,scene,stage,mats,opt.units))
    else:
        envelope(stage in ('finish','home'))
        if stage=='drawing':blueprint()
        if stage=='home':furnish()
    if opt.closeup:
        apply_closeup()
    subset=list(frames) if opt.closeup else [f for f in frames if stage in spans(f)]
    take='closeup' if opt.closeup else stage
    print("BUILT",stage,len(scene.objects),"objects",len(subset),"frames",flush=True)
    scene.frame_set(subset[len(subset)//2] if subset else 1)
    if opt.save:
        bpy.ops.wm.save_as_mainfile(filepath=str(out/(take+'.blend')),compress=True)
    if opt.skip_render:return
    dest=out/take
    dest.mkdir(exist_ok=True)
    for f in subset:
        path=dest/f"{f:04d}.png"
        if path.exists(): continue
        t=time.monotonic()
        scene.frame_set(f)
        scene.render.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        print("FRAME",stage,f,round(time.monotonic()-t,2),"s",flush=True)
    print("DONE",stage,round(time.monotonic()-start,2),"s",flush=True)

for state in opt.states:
    run(state)
